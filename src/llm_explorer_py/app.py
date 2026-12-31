"""Textual TUI frontend for llm-explorer."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.widgets import Button, Header, Select, Static

from llm_explorer_py.estimator import (
    DEFAULT_PCIE_PRESETS,
    DEFAULT_VRAM_PRESETS,
    GROUP_SIZE_OPTIONS,
    MTP_TOKENS_PER_STEP_OPTIONS,
    PREFILL_BATCH_STEPS,
    PREFILL_FULL_EXPERT_THRESHOLD,
    SCHEME_ORDER,
    estimate_plan,
    format_bytes,
    format_duration,
    format_params,
)
from llm_explorer_py.grouper import group_checkpoint
from llm_explorer_py.lookup import open_sensitivity_search
from llm_explorer_py.models import CheckpointReport, ComponentGroup, Placement, PlanEstimate
from llm_explorer_py.parser import CheckpointError, load_checkpoint

THRESHOLD_STEP_BYTES = int(0.10 * 1024**3)
_GS_AUTO = -1


def _render_bar(used: int, capacity: int, width: int = 24) -> str:
    if capacity <= 0:
        return "░" * width
    ratio = max(0.0, used / capacity)
    filled = min(width, int(round(ratio * width)))
    bar = "█" * filled + "░" * (width - filled)
    return f"[{bar}] {ratio * 100:5.1f}%"


def _gs_options() -> list[tuple[str, int]]:
    opts: list[tuple[str, int]] = [("auto", _GS_AUTO)]
    for gs in GROUP_SIZE_OPTIONS:
        opts.append(("tensor" if gs == 0 else f"gs{gs}", gs))
    return opts


def _dom_safe(idx: int) -> str:
    return f"r{idx}"


class QuantAuditorApp(App[None]):
    """Interactive zero-load checkpoint auditor and placement simulator."""

    CSS = """
    Screen {
        background: $surface;
    }

    #meta-bar {
        height: auto;
        padding: 0 1;
        background: $panel;
        color: $text;
        border: round $primary-darken-2;
        margin: 0 1;
    }

    .controls-row {
        height: auto;
        padding: 0 1;
        margin-top: 1;
        align: left middle;
    }

    #vram-select {
        width: 30;
        margin-right: 2;
    }

    #pcie-select {
        width: 28;
        margin-right: 2;
    }

    #batch-select {
        width: 22;
        margin-right: 2;
    }

    #mtp-select {
        width: 26;
        margin-right: 1;
    }

    #bottom-bar {
        dock: bottom;
        height: 1;
        padding: 0 1;
        background: $panel;
        color: $text;
    }

    #grid-header {
        height: 1;
        padding: 0 1;
        margin: 1 1 0 1;
        background: $primary-darken-3;
        color: $text;
        text-style: bold;
    }

    #rows-scroll {
        height: 1fr;
        margin: 0 1;
        border: round $primary-darken-2;
    }

    .group-row {
        height: 3;
        padding: 0 1;
        align: left middle;
        border-bottom: solid $panel-lighten-1;
    }

    .col-comp {
        width: 16;
        content-align: left middle;
    }

    .col-params {
        width: 8;
        content-align: right middle;
        padding-right: 1;
    }

    .col-orig {
        width: 11;
        content-align: right middle;
        padding-right: 1;
    }

    .col-dtype {
        width: 17;
        content-align: left middle;
        padding-right: 1;
    }

    .col-quant {
        width: 13;
        margin-right: 1;
    }

    .col-gs {
        width: 13;
        margin-right: 1;
    }

    .col-size {
        width: 11;
        content-align: right middle;
        padding-right: 1;
    }

    .col-saved {
        width: 11;
        content-align: right middle;
        padding-right: 1;
    }

    .col-place {
        width: 8;
        min-width: 8;
        margin-right: 1;
    }

    .col-info {
        width: 6;
        min-width: 6;
    }

    #summary-panel {
        height: auto;
        padding: 0 1;
        margin: 1 1 0 1;
        background: $panel;
        border: round $primary-darken-2;
    }
    """

    BINDINGS = [
        Binding("t", "raise_threshold", "BF16 Cut+"),
        Binding("plus,equal", "raise_threshold", "Cut+", show=False),
        Binding("minus,underscore", "lower_threshold", "Cut-", show=False),
        Binding("g", "toggle_mode", "Group"),
        Binding("x", "quit", "Quit"),
    ]

    def __init__(
        self,
        report: CheckpointReport,
        vram_label: str = "RTX 5090 (32 GB)",
        pcie_label: str = "Gen4 x8",
        prefill_batch_size: int = 512,
        bf16_threshold_bytes: int = int(0.50 * 1024**3),
        grouping_mode: str = "component",
        mtp_enabled: bool = False,
        mtp_tokens_per_step: int = 2,
    ) -> None:
        super().__init__()
        self.report = report
        self.vram_label = vram_label if vram_label in DEFAULT_VRAM_PRESETS else "RTX 5090 (32 GB)"
        self.pcie_label = pcie_label if pcie_label in DEFAULT_PCIE_PRESETS else "Gen4 x8"
        self.prefill_batch_size = (
            prefill_batch_size if prefill_batch_size in PREFILL_BATCH_STEPS else 512
        )
        self.bf16_threshold_bytes = bf16_threshold_bytes
        self.grouping_mode = grouping_mode
        self.mtp_enabled = mtp_enabled
        self.mtp_tokens_per_step = (
            mtp_tokens_per_step if mtp_tokens_per_step in MTP_TOKENS_PER_STEP_OPTIONS else 2
        )
        self.groups: list[ComponentGroup] = group_checkpoint(
            self.report,
            mode=self.grouping_mode,
            bf16_threshold_bytes=self.bf16_threshold_bytes,
        )
        self._suppress_events = False
        self.title = "llm-explorer"
        self.sub_title = f"{report.meta.name} ({report.meta.format})"

    def _has_mtp_group(self) -> bool:
        return any(g.key == "mtp_draft" or g.key.endswith(".mtp_draft") for g in self.groups)

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        yield Static("", id="meta-bar")
        with Horizontal(classes="controls-row"):
            yield Select(
                [(label, label) for label in DEFAULT_VRAM_PRESETS],
                value=self.vram_label,
                allow_blank=False,
                id="vram-select",
            )
            yield Select(
                [
                    (f"{label} (~{link.effective_gbps:.1f} GB/s)", label)
                    for label, link in DEFAULT_PCIE_PRESETS.items()
                ],
                value=self.pcie_label,
                allow_blank=False,
                id="pcie-select",
            )
            yield Select(
                [(f"Batch B={b}", b) for b in PREFILL_BATCH_STEPS],
                value=self.prefill_batch_size,
                allow_blank=False,
                id="batch-select",
            )
            mtp_opts: list[tuple[str, int]] = [("MTP: Disabled", 1)]
            mtp_opts.extend(
                (f"MTP: {n} tok/step (1+{n - 1})", n) for n in MTP_TOKENS_PER_STEP_OPTIONS
            )
            yield Select(
                mtp_opts,
                value=self.mtp_tokens_per_step if self.mtp_enabled else 1,
                allow_blank=False,
                id="mtp-select",
            )
        with Horizontal(id="grid-header"):
            yield Static("Component", classes="col-comp")
            yield Static("Params", classes="col-params")
            yield Static("Orig", classes="col-orig")
            yield Static("Orig DType/GS", classes="col-dtype")
            yield Static("Target", classes="col-quant")
            yield Static("Group Sz", classes="col-gs")
            yield Static("Size", classes="col-size")
            yield Static("Saved", classes="col-saved")
            yield Static("Place", classes="col-place")
            yield Static("Info", classes="col-info")
        yield VerticalScroll(id="rows-scroll")
        yield Static("", id="summary-panel")
        yield Static("", id="bottom-bar")

    async def on_mount(self) -> None:
        await self._rebuild_rows()
        self._refresh_metrics()

    async def _rebuild_rows(self) -> None:
        scroll = self.query_one("#rows-scroll", VerticalScroll)
        await scroll.remove_children()
        gs_opts = _gs_options()
        quant_opts = [(s, s) for s in SCHEME_ORDER]

        self._suppress_events = True
        try:
            for idx, g in enumerate(self.groups):
                tag = _dom_safe(idx)
                gs_val = _GS_AUTO if g.target_group_size is None else g.target_group_size
                row = Horizontal(
                    Static(g.label, classes="col-comp", id=f"comp-{tag}"),
                    Static(format_params(g.params), classes="col-params", id=f"params-{tag}"),
                    Static(format_bytes(g.orig_bytes), classes="col-orig", id=f"orig-{tag}"),
                    Static(g.orig_format or "—", classes="col-dtype", id=f"dtype-{tag}"),
                    Select(
                        quant_opts,
                        value=g.target_scheme,
                        allow_blank=False,
                        compact=True,
                        classes="col-quant",
                        id=f"quant-{tag}",
                    ),
                    Select(
                        gs_opts,
                        value=gs_val,
                        allow_blank=False,
                        compact=True,
                        disabled=(g.target_scheme in {"KEEP", "BF16"}),
                        classes="col-gs",
                        id=f"gs-{tag}",
                    ),
                    Static("", classes="col-size", id=f"size-{tag}"),
                    Static("", classes="col-saved", id=f"saved-{tag}"),
                    Button(
                        g.placement.value,
                        compact=True,
                        variant="primary" if g.placement == Placement.RAM else "default",
                        classes="col-place",
                        id=f"place-{tag}",
                    ),
                    Button("[?]", compact=True, classes="col-info", id=f"info-{tag}"),
                    classes="group-row",
                    id=f"row-{tag}",
                )
                await scroll.mount(row)
        finally:
            self._suppress_events = False

    def _current_plan(self) -> PlanEstimate:
        vram_cap = DEFAULT_VRAM_PRESETS[self.vram_label]
        pcie = DEFAULT_PCIE_PRESETS[self.pcie_label]
        return estimate_plan(
            meta=self.report.meta,
            groups=self.groups,
            vram_capacity_bytes=vram_cap,
            pcie_gbps=pcie.effective_gbps,
            prefill_batch_size=self.prefill_batch_size,
            mtp_enabled=self.mtp_enabled,
            mtp_tokens_per_step=self.mtp_tokens_per_step,
        )

    def _refresh_metrics(self) -> None:
        meta = self.report.meta
        plan = self._current_plan()

        # Meta bar (model info + streaming assumptions)
        moe_text = (
            f"MoE {meta.num_experts_per_tok}/{meta.num_experts}"
            if meta.is_moe
            else "dense / non-MoE"
        )
        quant_badge = f" · pre-quant: {meta.quant_method or 'yes'}" if meta.is_prequantized else ""
        tie_badge = " · tied-emb" if meta.tie_word_embeddings else ""
        prefill_note = (
            f"B > {PREFILL_FULL_EXPERT_THRESHOLD}: 100% experts/batch assumed"
            if self.prefill_batch_size > PREFILL_FULL_EXPERT_THRESHOLD
            else f"B ≤ {PREFILL_FULL_EXPERT_THRESHOLD}: uniform hit-rate curve"
        )
        mtp_note = " · MTP assumes 100% draft tokens accepted" if self.mtp_enabled else ""
        if self.mtp_enabled and not self._has_mtp_group():
            mtp_note += " (no mtp/draft tensors detected)"
        meta_line = (
            f"[b]{meta.name}[/b]  ·  {meta.format.upper()}  ·  arch: {meta.architecture}  ·  "
            f"{moe_text}  ·  {meta.shard_count} shard(s)  ·  "
            f"{format_bytes(self.report.total_bytes)} on disk{quant_badge}{tie_badge}\n"
            f"[dim]{prefill_note}{mtp_note}[/dim]"
        )
        if meta.warnings:
            meta_line += f"\n[yellow]Warning: {meta.warnings[0]}[/yellow]"
        self.query_one("#meta-bar", Static).update(meta_line)

        # Bottom bar: keybinds paired directly with their live state
        self.query_one("#bottom-bar", Static).update(
            f"[b][t][/b]/[b][+/-][/b] BF16 cut < [b]{format_bytes(self.bf16_threshold_bytes)}[/b]   "
            f"[b][g][/b] Group: [b]{self.grouping_mode}[/b]   "
            f"[b][x][/b] Quit"
        )

        # Update each row in place (no flicker!)
        self._suppress_events = True
        try:
            for idx, (g, g_est) in enumerate(zip(self.groups, plan.groups)):
                tag = _dom_safe(idx)
                try:
                    comp_w = self.query_one(f"#comp-{tag}", Static)
                    size_w = self.query_one(f"#size-{tag}", Static)
                    saved_w = self.query_one(f"#saved-{tag}", Static)
                    quant_w = self.query_one(f"#quant-{tag}", Select)
                    gs_w = self.query_one(f"#gs-{tag}", Select)
                    place_w = self.query_one(f"#place-{tag}", Button)
                except Exception:
                    continue

                if not g_est.active:
                    comp_w.update(f"[dim]{g_est.label} (off)[/dim]")
                    size_w.update("[dim]0 B[/dim]")
                    saved_w.update("[dim]—[/dim]")
                    quant_w.disabled = True
                    gs_w.disabled = True
                    place_w.disabled = True
                    place_w.label = "OFF"
                    place_w.variant = "default"
                else:
                    comp_w.update(g_est.label)
                    size_w.update(format_bytes(g_est.est_bytes))
                    saved_w.update(format_bytes(g_est.saved_bytes) if g_est.saved_bytes != 0 else "—")
                    quant_w.disabled = False
                    if quant_w.value != g.target_scheme:
                        quant_w.value = g.target_scheme
                    gs_w.disabled = g.target_scheme in {"KEEP", "BF16"}
                    desired_gs = _GS_AUTO if g.target_group_size is None else g.target_group_size
                    if gs_w.value != desired_gs:
                        gs_w.value = desired_gs
                    place_w.disabled = False
                    place_w.label = g_est.placement.value
                    place_w.variant = "primary" if g_est.placement == Placement.RAM else "default"
        finally:
            self._suppress_events = False

        # Summary & streaming panel
        vram_bar = _render_bar(plan.vram_used_bytes, plan.vram_capacity_bytes)
        kv_color = "green" if plan.kv_headroom_bytes >= 0 else "red"
        lines = [
            f"VRAM Used:  [b]{format_bytes(plan.vram_used_bytes)}[/b] / "
            f"{format_bytes(plan.vram_capacity_bytes)}  {vram_bar}  "
            f"KV Headroom: [{kv_color}][b]{format_bytes(plan.kv_headroom_bytes)}[/b][/{kv_color}]",
        ]
        if plan.ram_used_bytes > 0:
            off_list = ", ".join(plan.offloaded_groups[:4])
            if len(plan.offloaded_groups) > 4:
                off_list += ", …"
            lines.append(f"System RAM: [cyan][b]{format_bytes(plan.ram_used_bytes)}[/b][/cyan] ({off_list})")
        else:
            lines.append("System RAM: 0 B (everything placed in VRAM)")

        if plan.decode_stream:
            d = plan.decode_stream
            if d.mtp_tokens_per_step > 1:
                mtp_extra = f" incl. {format_bytes(d.mtp_ram_bytes)} MTP" if d.mtp_ram_bytes > 0 else ""
                lines.append(
                    f"Decode (MTP {d.mtp_tokens_per_step} tok/step, 100% acc.):  "
                    f"{format_bytes(d.bytes_per_batch)}/step{mtp_extra} "
                    f"({format_bytes(d.bytes_per_token)}/tok)  →  "
                    f"~{format_duration(d.seconds_per_batch)}/step "
                    f"(~{format_duration(d.seconds_per_token)}/tok @ {d.pcie_gbps:.1f} GB/s)"
                )
            else:
                lines.append(
                    f"Decode  (B=1):     {format_bytes(d.bytes_per_token)}/tok  →  "
                    f"~{format_duration(d.seconds_per_token)} PCIe floor (@ {d.pcie_gbps:.1f} GB/s)"
                )

        if plan.prefill_stream:
            pf = plan.prefill_stream
            hit_note = "100% assumed" if pf.assumed_full_batch else f"{pf.hit_fraction * 100:.1f}% est. hit"
            lines.append(
                f"Prefill (B={pf.batch_size:<4}):  {format_bytes(pf.bytes_per_batch)}/batch "
                f"({format_bytes(pf.bytes_per_token)}/tok, {hit_note})  →  "
                f"~{format_duration(pf.seconds_per_batch)}/batch "
                f"(~{format_duration(pf.seconds_per_token)}/tok)"
            )
        elif not plan.decode_stream:
            if meta.is_moe:
                lines.append("PCIe Stream: [dim]click VRAM on routed_experts (or MTP) to simulate RAM offload[/dim]")
            else:
                lines.append("PCIe Stream: [dim]not applicable (no routed MoE experts or offloaded MTP)[/dim]")

        self.query_one("#summary-panel", Static).update("\n".join(lines))

    def _parse_row_index(self, widget_id: str | None, prefix: str) -> int | None:
        if not widget_id or not widget_id.startswith(f"{prefix}-r"):
            return None
        try:
            idx = int(widget_id[len(prefix) + 2 :])
        except ValueError:
            return None
        return idx if 0 <= idx < len(self.groups) else None

    def on_select_changed(self, event: Select.Changed) -> None:
        if self._suppress_events:
            return
        sid = event.select.id
        if sid == "vram-select" and isinstance(event.value, str):
            self.vram_label = event.value
            self._refresh_metrics()
        elif sid == "pcie-select" and isinstance(event.value, str):
            self.pcie_label = event.value
            self._refresh_metrics()
        elif sid == "batch-select" and isinstance(event.value, int):
            self.prefill_batch_size = event.value
            self._refresh_metrics()
        elif sid == "mtp-select" and isinstance(event.value, int):
            if event.value <= 1:
                self.mtp_enabled = False
            else:
                self.mtp_enabled = True
                self.mtp_tokens_per_step = event.value
            self._refresh_metrics()
        elif (idx := self._parse_row_index(sid, "quant")) is not None and isinstance(event.value, str):
            self.groups[idx].target_scheme = event.value
            self._refresh_metrics()
        elif (idx := self._parse_row_index(sid, "gs")) is not None and isinstance(event.value, int):
            self.groups[idx].target_group_size = None if event.value == _GS_AUTO else event.value
            self._refresh_metrics()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if (idx := self._parse_row_index(bid, "place")) is not None:
            g = self.groups[idx]
            g.placement = Placement.RAM if g.placement == Placement.VRAM else Placement.VRAM
            self._refresh_metrics()
        elif (idx := self._parse_row_index(bid, "info")) is not None:
            g = self.groups[idx]
            opened, url = open_sensitivity_search(self.report.meta.name, g.label)
            if opened:
                self.notify(f"Opened search for {g.label}")
            else:
                self.notify(f"Search URL (copied if supported): {url}", timeout=8)

    def _apply_threshold(self) -> None:
        for g in self.groups:
            if g.key in {"router", "norms"} or (
                g.orig_bytes < self.bf16_threshold_bytes and g.key != "routed_experts"
            ):
                g.target_scheme = "BF16"
        self._refresh_metrics()

    def action_raise_threshold(self) -> None:
        self.bf16_threshold_bytes += THRESHOLD_STEP_BYTES
        self._apply_threshold()

    def action_lower_threshold(self) -> None:
        self.bf16_threshold_bytes = max(0, self.bf16_threshold_bytes - THRESHOLD_STEP_BYTES)
        self._apply_threshold()

    async def action_toggle_mode(self) -> None:
        self.grouping_mode = "layer" if self.grouping_mode == "component" else "component"
        self.groups = group_checkpoint(
            self.report,
            mode=self.grouping_mode,
            bf16_threshold_bytes=self.bf16_threshold_bytes,
        )
        await self._rebuild_rows()
        self._refresh_metrics()


def render_text_summary(
    report: CheckpointReport,
    vram_label: str,
    pcie_label: str,
    prefill_batch_size: int,
    bf16_threshold_bytes: int,
    grouping_mode: str,
    mtp_enabled: bool = False,
    mtp_tokens_per_step: int = 2,
) -> str:
    """Print a clean non-interactive summary (useful for scripting/smoke tests)."""
    groups = group_checkpoint(
        report,
        mode=grouping_mode,
        bf16_threshold_bytes=bf16_threshold_bytes,
    )
    plan = estimate_plan(
        meta=report.meta,
        groups=groups,
        vram_capacity_bytes=DEFAULT_VRAM_PRESETS[vram_label],
        pcie_gbps=DEFAULT_PCIE_PRESETS[pcie_label].effective_gbps,
        prefill_batch_size=prefill_batch_size,
        mtp_enabled=mtp_enabled,
        mtp_tokens_per_step=mtp_tokens_per_step,
    )
    lines = [
        f"Model: {report.meta.name} ({report.meta.format}, arch={report.meta.architecture}, "
        f"{report.meta.shard_count} shard(s))",
        f"Total on disk: {format_bytes(report.total_bytes)} | Params: {format_params(report.total_params)}",
        f"MoE: {report.meta.num_experts_per_tok}/{report.meta.num_experts}" if report.meta.is_moe else "MoE: no",
        f"MTP: enabled ({mtp_tokens_per_step} tok/step, assumes 100% accepted)" if mtp_enabled else "MTP: off",
    ]
    if report.meta.is_prequantized:
        lines.append(f"Pre-quantized: {report.meta.quant_method or 'yes'}")
    for w in report.meta.warnings:
        lines.append(f"Warning: {w}")
    lines.append("")
    lines.append(
        f"{'Component':<17} {'Params':>8} {'Orig':>10} {'Orig DType':<16} {'Target':>12} {'Size':>10} {'Place':>6}"
    )
    lines.append("-" * 85)
    for g in plan.groups:
        place_label = "OFF" if not g.active else g.placement.value
        size_label = "0 B" if not g.active else format_bytes(g.est_bytes)
        tgt_label = g.target_scheme if g.effective_group_size == 0 else f"{g.target_scheme}/gs{g.effective_group_size}"
        lines.append(
            f"{g.label:<17} {format_params(g.params):>8} {format_bytes(g.orig_bytes):>10} "
            f"{(g.orig_format or '—'):<16} {tgt_label:>12} {size_label:>10} {place_label:>6}"
        )
    lines.append("-" * 85)
    lines.append(
        f"VRAM Used: {format_bytes(plan.vram_used_bytes)} / {format_bytes(plan.vram_capacity_bytes)} "
        f"| KV Headroom: {format_bytes(plan.kv_headroom_bytes)}"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="llm-explorer",
        description="Zero-load TUI for auditing .safetensors and .gguf checkpoints.",
    )
    parser.add_argument("path", type=Path, help="Path to a .safetensors/.gguf file or checkpoint directory")
    parser.add_argument("--vram", choices=list(DEFAULT_VRAM_PRESETS), default="RTX 5090 (32 GB)")
    parser.add_argument("--pcie", choices=list(DEFAULT_PCIE_PRESETS), default="Gen4 x8")
    parser.add_argument(
        "--batch",
        type=int,
        choices=list(PREFILL_BATCH_STEPS),
        default=512,
        help="Initial prefill batch size B (default: 512)",
    )
    parser.add_argument("--mtp", action="store_true", help="Enable MTP speculative decoding estimate")
    parser.add_argument(
        "--mtp-tokens",
        type=int,
        choices=list(MTP_TOKENS_PER_STEP_OPTIONS),
        default=2,
        help="MTP tokens emitted per decode step assuming 100%% acceptance (default: 2)",
    )
    parser.add_argument(
        "--bf16-threshold-gb",
        type=float,
        default=0.50,
        help="Auto-keep components smaller than this in BF16 (default: 0.50 GiB)",
    )
    parser.add_argument("--mode", choices=["component", "layer"], default="component")
    parser.add_argument("--summary", action="store_true", help="Print a text summary and exit (no TUI)")
    args = parser.parse_args(argv)

    try:
        report = load_checkpoint(args.path)
    except CheckpointError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    threshold_bytes = int(args.bf16_threshold_gb * 1024**3)
    if args.summary:
        print(
            render_text_summary(
                report=report,
                vram_label=args.vram,
                pcie_label=args.pcie,
                prefill_batch_size=args.batch,
                bf16_threshold_bytes=threshold_bytes,
                grouping_mode=args.mode,
                mtp_enabled=args.mtp,
                mtp_tokens_per_step=args.mtp_tokens,
            )
        )
        return 0

    app = QuantAuditorApp(
        report=report,
        vram_label=args.vram,
        pcie_label=args.pcie,
        prefill_batch_size=args.batch,
        bf16_threshold_bytes=threshold_bytes,
        grouping_mode=args.mode,
        mtp_enabled=args.mtp,
        mtp_tokens_per_step=args.mtp_tokens,
    )
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

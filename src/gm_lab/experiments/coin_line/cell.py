"""
Run one coin-line cell
----------------------
One cell is one (line length, width, init scale, step size, coin distribution) setting,
trained for every seed at once. Each attempt gets its own new folder; nothing is overwritten.

1. Make the cell's new run folder.
2. Save what this cell will do (settings, coin record, seed scheme, code, versions, device,
   threads) and mark it running.
3. Build the exact training data, checked against A8, and the watched states.
4. Draw every seed's start from its own generator.
5. Train all seeds at once, recording checkpoints and tracking the coin-at-0 signs every step.
6. Summarise the verdicts, the state map, switch times, dead units and saturation.
7. Save the arrays and the summary, then mark the cell complete with their hashes.

On any exception, including Ctrl-C, the cell is marked failed with the reason and the error
is re-raised unchanged.

Docs: ./architecture.md
"""

from collections.abc import Callable
from datetime import datetime
from typing import Any

from gm_lab.core.logging_setup import bind_run_id, log_to_file
from gm_lab.tasks.coin_line.cell_steps import (
    RUN_LOG,
    SweepContext,
    cell_training_set,
    draw_cell_start,
    elapsed_seconds,
    make_cell_folder,
    record_cell_failure,
    save_cell_identity,
    save_cell_results,
    train_cell,
)
from gm_lab.tasks.coin_line.settings import CellConfig, cell_entry
from gm_lab.tasks.coin_line.summaries import cell_arrays, summarise_cell


def run_cell(
    cell: CellConfig, sweep: SweepContext, clock: Callable[[], datetime]
) -> dict[str, Any]:
    """Train one cell into a new run folder and return its summary."""
    started = clock()
    # 1. Make the cell's new run folder.
    folder = make_cell_folder(sweep, cell, started)
    with bind_run_id(folder.name), log_to_file(folder / RUN_LOG):
        try:
            # 2. Save what this cell will do, then mark it running.
            save_cell_identity(folder, sweep, cell, started)
            # 3. Build the exact training data (checked against A8) and the watched states.
            phase, watched = cell_training_set(cell, sweep.device)
            # 4. Draw every seed's start from its own generator.
            start = draw_cell_start(sweep, cell)
            # 5. Train all seeds at once, tracking the coin-at-0 signs at every step.
            record = train_cell(sweep, cell, start, phase, watched)
            # 6. Turn the record into saved arrays, and summarise them.
            arrays = cell_arrays(record)
            summary = summarise_cell(
                cell_entry(sweep.config, cell), arrays, elapsed_seconds(started, clock())
            )
            # 7. Save the arrays and the summary, then mark the cell complete.
            save_cell_results(folder, arrays, summary, clock())
        except BaseException as error:
            # Mark the cell failed with the reason, then let the error through unchanged.
            record_cell_failure(folder, clock(), error)
            raise
    return summary

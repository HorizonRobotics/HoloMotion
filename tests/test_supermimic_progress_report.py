import json
from threading import Event

import pytest

from holomotion.src.algo.supermimic import progress_report


@pytest.mark.parametrize("enabled", [False, True])
def test_report_order_and_immutable_values(tmp_path, enabled, capsys):
    writer = progress_report.ProgressReport(tmp_path, enabled)
    summary = {"clock": [0]}
    for step in range(3):
        summary["clock"][0] = step
        writer.write(summary)
    writer.close()
    expected = [{"clock": [step]} for step in range(3)]
    assert json.loads((tmp_path / "progress.json").read_text()) == expected[-1]
    lines = (tmp_path / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(line) for line in lines] == expected
    assert capsys.readouterr().out.splitlines() == lines


def test_pending_write_error_reaches_caller(tmp_path, monkeypatch):
    entered = Event()

    def fail(*args):
        entered.set()
        raise OSError("failed to publish progress")

    monkeypatch.setattr(progress_report, "write_files", fail)
    writer = progress_report.ProgressReport(tmp_path, True)
    writer.write({"clock": [1]})
    assert entered.wait(timeout=5)
    with pytest.raises(OSError, match="failed to publish progress"):
        writer.close()

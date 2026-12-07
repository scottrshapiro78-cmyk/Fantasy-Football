"""Run state (STATE.md + run_log.csv): reuse a run only when its inputs fingerprint matches and its outputs exist."""
import importlib


def _state(tmp_path, monkeypatch):
    pf = tmp_path / "ff-model"
    (pf / "inputs" / "expert").mkdir(parents=True)
    monkeypatch.setenv("FF_PROJECT_DIR", str(pf))
    import ffmodel.state as st
    return importlib.reload(st), pf


def test_log_fresh_and_render(tmp_path, monkeypatch):
    st, pf = _state(tmp_path, monkeypatch)
    (pf / "STATE.md").write_text("# STATE\nhand-written header\n")
    out = pf / "test_state_only_output.xlsx"  # unique: fresh() also looks in data/output, which may hold real builds
    out.write_text("x")
    fp = st.fingerprint({"week": 12, "news": "a"})
    assert fp == st.fingerprint({"news": "a", "week": 12})
    assert fp != st.fingerprint({"week": 12, "news": "b"})
    st.log("weekly_refresh", 13, outputs=[out], fingerprint=fp, note="test")
    assert st.fresh("weekly_refresh", fp)["week"] == "13"
    assert st.fresh("weekly_refresh", "other") is None
    st.log("weekly_refresh", 13, status="skipped", fingerprint=fp)
    assert st.fresh("weekly_refresh", fp) is not None  # a skip does not replace the run it reused
    out.unlink()
    assert st.fresh("weekly_refresh", fp) is None  # outputs gone: rebuild
    text = (pf / "STATE.md").read_text()
    assert "hand-written header" in text and st.BEGIN in text and "weekly_refresh" in text
    st.render()
    assert (pf / "STATE.md").read_text().count(st.BEGIN) == 1


def test_log_flags_outputs_not_copied(tmp_path, monkeypatch):
    from ffmodel import state
    pf = tmp_path / "pf"
    pf.mkdir()
    monkeypatch.setattr(state, "PF", pf)
    built = tmp_path / "weekly_2026_wk99_burbs.xlsx"
    built.write_text("x")
    assert state.not_in_project_folder([built]) == ["weekly_2026_wk99_burbs.xlsx"]
    row = state.log("build_weekly", 99, outputs=[built], note="test", render_state=False)
    assert "NOT COPIED" in row["note"]
    (pf / built.name).write_text("x")
    assert state.not_in_project_folder([built]) == []

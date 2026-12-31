"""Deleting the folder of an earlier run where the system refuses at first, as Windows does for
write-protected folders and for those a synchronisation holds."""

from __future__ import annotations

import os

import pytest

import run_chain


def folder_of_an_earlier_run(tmp_path):
    folder = tmp_path / "example_run"
    (folder / "Data" / "2017").mkdir(parents=True)
    (folder / "Data" / "2017" / "list.xlsx").write_text("x")
    return folder


@pytest.mark.parametrize("refusals", [1, 3])
def test_a_refused_folder_is_tried_again(tmp_path, monkeypatch, refusals):
    folder = folder_of_an_earlier_run(tmp_path)
    rmdir, left = os.rmdir, [refusals]

    def refusing(path, *args, **kwargs):
        if str(path).endswith("2017") and left[0]:
            left[0] -= 1
            raise PermissionError(5, "Access denied", str(path))
        rmdir(path, *args, **kwargs)

    monkeypatch.setattr(os, "rmdir", refusing)
    monkeypatch.setattr(run_chain.time, "sleep", lambda seconds: None)
    run_chain.remove_folder(folder)
    assert left == [0] and not folder.exists()


def test_a_folder_that_stays_refused_is_named(tmp_path, monkeypatch):
    folder = folder_of_an_earlier_run(tmp_path)

    def refusing(path, *args, **kwargs):
        raise PermissionError(5, "Access denied", str(path))

    monkeypatch.setattr(os, "rmdir", refusing)
    monkeypatch.setattr(run_chain.time, "sleep", lambda seconds: None)
    with pytest.raises(SystemExit, match="cannot be deleted"):
        run_chain.remove_folder(folder)


def test_a_missing_folder_is_fine(tmp_path):
    run_chain.remove_folder(tmp_path / "nothing")

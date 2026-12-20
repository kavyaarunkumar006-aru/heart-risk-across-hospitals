import numpy as np
import pandas as pd
import pytest

from heartrisk.data import COLUMNS, SITES, clean, load_all, read_site

ROWS = [
    "63.0,1.0,1.0,145.0,233.0,1.0,2.0,150.0,0.0,2.3,3.0,0.0,6.0,0",
    "67.0,1.0,4.0,160.0,0,0.0,2.0,108.0,1.0,1.5,2.0,?,?,2",
    "40,1,4,0,?,0,0,114,1,2,2,?,7,1",
    "50,0,3,120,219,0,0,158,0,1.6,2,0,3,?",
]


@pytest.fixture
def raw_dir(tmp_path):
    for fname in SITES.values():
        (tmp_path / fname).write_text("\n".join(ROWS) + "\n")
    return tmp_path


def test_read_site_parses_question_marks_as_missing(raw_dir):
    df = read_site(raw_dir / SITES["hungary"], "hungary")
    assert list(df.columns) == COLUMNS + ["site"]
    assert df.loc[1, ["ca", "thal"]].isna().all()
    assert (df["site"] == "hungary").all()


def test_clean_turns_impossible_zeros_into_missing():
    df = pd.DataFrame([[63, 1, 1, 0, 0, 1, 2, 150, 0, 2.3, 3, 0, 6, 0]], columns=COLUMNS)
    out = clean(df)
    assert np.isnan(out.loc[0, "chol"]) and np.isnan(out.loc[0, "trestbps"])
    assert out.loc[0, "ca"] == 0  # zero vessels is a real value, keep it


def test_clean_builds_binary_target_and_drops_unlabelled(raw_dir):
    df = clean(read_site(raw_dir / SITES["cleveland"], "cleveland"))
    assert len(df) == 3  # last row has no label
    assert df["target"].tolist() == [0, 1, 1]


def test_load_all_combines_sites(raw_dir):
    df = load_all(raw_dir)
    assert set(df["site"]) == set(SITES)
    assert len(df) == 3 * len(SITES)


def test_load_all_explains_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="processed"):
        load_all(tmp_path)

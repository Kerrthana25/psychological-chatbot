import os
import pytest
from stress_model import load_model, train_from_csv

def test_train_and_load(tmp_path):
    # create small training CSV
    csv_path = tmp_path / "data.csv"
    csv_path.write_text('text,stress_level\n"i am fine",low\n"i am overwhelmed",high\n')
    result = train_from_csv(str(csv_path))
    assert 'accuracy' in result
    m = load_model()
    assert m is not None
"""Offline unit tests for pkbrokers/scripts/encrypt_market_data.py (no network/DB)."""
import json
import pickle

import pandas as pd
import pytest

from PKDevTools.classes.PKDataCrypto import PKDataCrypto
from pkbrokers.scripts import encrypt_market_data as emd


class _FakeDB:
    def __init__(self):
        self.store = {}

    def getDataKeys(self, keyDate=None):
        if keyDate:
            return self.store.get(keyDate)
        if not self.store:
            return None
        return self.store[max(self.store)]

    def saveDataKeys(self, keyDate, baseKey, paidKey):
        self.store[keyDate] = {"date": keyDate, "baseKey": baseKey, "paidKey": paidKey}
        return True


def test_encrypt_day_pkl_splits_and_encrypts_with_distinct_keys(tmp_path):
    db = _FakeDB()
    dates = pd.to_datetime(["2026-12-29", "2026-12-30"])
    original = {"RELIANCE": pd.DataFrame({"Close": [2800.0, 2850.0]}, index=dates)}
    src_pkl = tmp_path / "stock_data_30122026.pkl"
    src_pkl.write_bytes(pickle.dumps(original))

    out_dir = tmp_path / "out"
    manifest = emd.encrypt_day_pkl(str(src_pkl), str(out_dir), "30122026", db=db)
    assert manifest["latest_date"] == "2026-12-30"
    assert (out_dir / "data_manifest.json").exists()

    keys = db.getDataKeys("2026-12-30")
    base_blob = (out_dir / "stock_data_base_30122026.pkl.enc").read_bytes()
    delta_blob = (out_dir / "stock_data_delta_30122026.pkl.enc").read_bytes()

    # Free/Trial user with only baseKey can decrypt Base (< T) but NOT Delta (T)
    base_data = PKDataCrypto.decryptPickle(base_blob, keys["baseKey"], aad=b"2026-12-30:base")
    assert list(base_data["RELIANCE"].index.strftime("%Y-%m-%d")) == ["2026-12-29"]
    with pytest.raises(ValueError):
        PKDataCrypto.decryptPickle(delta_blob, keys["baseKey"], aad=b"2026-12-30:delta")

    # Paid user with baseKey  paidKey reconstructs full dataset
    delta_data = PKDataCrypto.decryptPickle(delta_blob, keys["paidKey"], aad=b"2026-12-30:delta")
    merged = PKDataCrypto.mergeBaseAndDelta(base_data, delta_data)
    pd.testing.assert_frame_equal(merged["RELIANCE"], original["RELIANCE"])

    # Manifest holds no keys and no OHLCV
    manifest_text = (out_dir / "data_manifest.json").read_text()
    assert keys["baseKey"] not in manifest_text
    assert keys["paidKey"] not in manifest_text
    assert json.loads(manifest_text)["base_file"] == "stock_data_base_30122026.pkl.enc"


def test_encrypt_intraday_and_db_zip_reuse_same_daily_keys(tmp_path):
    db = _FakeDB()
    src_zip = tmp_path / "instrument_history_day_30122026.db.zip"
    src_zip.write_bytes(b"PK\x03\x04fake-sqlite-zip-payload")
    enc_zip = tmp_path / "instrument_history_day_30122026.db.zip.enc"
    dec_zip = tmp_path / "restored.db.zip"

    emd.encrypt_db_zip(str(src_zip), str(enc_zip), "30122026", "day", db=db)
    keys_after_db = dict(db.getDataKeys("2026-12-30"))
    emd.decrypt_db_zip(str(enc_zip), str(dec_zip), "30122026", "day", db=db)
    assert dec_zip.read_bytes() == src_zip.read_bytes()

    src_intra = tmp_path / "intraday_stock_data_30122026.pkl"
    src_intra.write_bytes(pickle.dumps({"INFY": [1, 2, 3]}))
    out_dir = tmp_path / "intra_out"
    emd.encrypt_intraday_pkl(
        str(src_intra), str(out_dir),
        "intraday_stock_data_30122026.pkl", "intraday_1m_candles.pkl",
        "30122026", "minute", db=db,
    )
    # Reused the exact same daily key pair
    assert db.getDataKeys("2026-12-30") == keys_after_db
    intra_blob = (out_dir / "intraday_stock_data_30122026.pkl.enc").read_bytes()
    assert pickle.loads(
        PKDataCrypto.decryptBytes(intra_blob, keys_after_db["paidKey"], aad=b"2026-12-30:intraday:minute")
    ) == {"INFY": [1, 2, 3]}
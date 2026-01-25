# models/model_A.py

def run(cfg: dict) -> dict:
    """
    Aモデル（現行簡易モデル）
    app.py からはこの関数だけ呼ぶ
    """
    # いまはダミーでOK（あとで移す）
    return {
        "T_map": None,
        "i_map": None,
        "pO2_map": None,
        "metrics": {},
        "meta": {"model": "A"},
    }

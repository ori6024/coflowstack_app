# SOFC Coflow Stack App (Streamlit)

SOFC coflowの簡易2D分布モデル（TEMP / Current Density / pO2）を可視化するStreamlitアプリ。

## Run locally
```bash
python -m venv .venv
# Windows:
.\.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
## Tips
- パラメータは画面左の「設定の保存・復元」からJSONで保存できます。
- Streamlit Cloud上ではローカル保存はできないため、JSONは必ずダウンロードしてください。
- TEMPのピーク位置は enthalpy_carry と h_env の組み合わせで大きく変わります。
- V一定モードでは電流・温度が出やすく、I一定モードでは分布が平坦になりやすいです。





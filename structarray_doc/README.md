# Milvus 3.0 の StructArray を使ってみよう ― 文書の構造と文脈を活かした検索

- [Notebook](document_retrieval.ipynb)
- [解説記事](document_retrieval_ja.md)
- `samples/`：4件の架空の故障報告書、JSON、AI生成の写真・検索用写真、振動推移図

Zilliz Cloud / PyMilvus 3.0.4、Python 3.9以上を想定。Milvus OSS 3.0.7 への接続コードも Notebook にコメントアウトして記載しています。`pip install -r requirements.txt` の後、Notebook をこのディレクトリで上から順に実行します。接続先とトークンは環境変数 ZILLIZ_URI / ZILLIZ_TOKEN で指定できます。任意の実Embedding編にはNotebook内の追加依存ライブラリが必要です。人工ベクトルは期待値の説明用です。サーバーおよびモデル実行は未検証。画像は実機故障写真ではありません。

画像ベクトルのない要素には非ゼロのダミーベクトルを格納し、`has_image` と `element_filter` で画像検索対象を限定します。要素単位NULLには依存しません。

[Milvus 日本ユーザー会 Slack](https://join.slack.com/t/milvus-japan/shared_invite/zt-4jndum9qd-yzoc8S9lWelrYpi5L6myfw)

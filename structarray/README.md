# Milvus 3.0 の StructArray を使ってみよう ― 商品画像検索の実装例

ECサイトの商品画像検索を題材に、StructArray の検索機能を Python で試すハンズオンです。

## ファイル

- [Jupyter Notebook](./milvus_3_structarray_hands_on.ipynb)：セルを上から順番に実行
- [解説記事（Markdown）](./milvus_3_structarray_hands_on_ja.md)：各機能の説明と期待結果
- [requirements.txt](./requirements.txt)：PyMilvus のバージョン指定

## 実行方法

Milvus OSS 3.0.7（または対象機能に対応した Zilliz Cloud）、Python 3.9 以上を用意します。起動済みのサーバーに接続してください。

```bash
cd structarray
python -m pip install -r requirements.txt
python -m pip install jupyterlab
jupyter lab
```

Notebook を開き、接続先を設定して上から順に実行します。基本編では人工ベクトルを使用し、オプションの PNG 画像検索では CLIP を使用します（追加ライブラリのインストールは Notebook 内で案内）。PNG サンプルは別途 images/ に配置してください。

## 検証範囲

Entity-level Search（MaxSim）、Element-level Search、MATCH 系演算子、element_filter、Grouping Search、Hybrid Search、Flat Schema との比較、局所更新、および PNG 画像検索の実装例を収録しています。

コードの構文と人工ベクトルの期待値は確認済みですが、Milvus Server での実行および CLIP 推論は未検証です。期待結果は実測ログではありません。

ご質問は [Milvus 日本ユーザー会 Slack](https://join.slack.com/t/milvus-japan/shared_invite/zt-4jndum9qd-yzoc8S9lWelrYpi5L6myfw) へ。

## 関連ハンズオン

- [Milvus 3.0 の StructArray を使ってみよう ― 文書の構造と文脈を活かした検索](./document_retrieval/)

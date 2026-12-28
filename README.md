# index-futures-trading

株価指数先物（日経225マイクロ先物など）の自動取引のための、
バックテストと発注コードを管理する private リポジトリ。

## セットアップ

Python環境は [uv](https://docs.astral.sh/uv/) で管理する。
uv を入れたら、リポジトリのルートで:

    uv sync                 # 依存を .venv に入れる（初回のみ）
    make ci                 # lint + テスト
    uv run python -m live.paper run        # ペーパートレード日次記録
    uv run python backtest/import_225labo.py <フォルダ>   # 225Labo取り込み

## エージェント向け入口（Claude Code等のプログラム専門AIへ）

このリポジトリを引き継ぐエージェントは、まず次の順に読むこと。

1. `docs/roadmap.md` — 現在地、マスト（発注開始までの必須）と
   次のステップ（利益改善）の区分、フェーズと完了条件
2. `docs/research-log.md` — 検証の記録。何を試して何が候補でないか、
   累計試行回数。新しい検証はここに追記する
3. `docs/data-sources.md` — データの入手先と形式
   （225Labo先物実データは `data/225labo/` にローカル保存、gitignore）
4. `docs/broker-and-account.md` — 証券会社・口座・手数料・API条件
5. `.muse/skills/strategy-research-loop/SKILL.md` — 戦略研究の作法
6. `live/README.md` — 発注・リスク管理・ペーパートレード・
   API実機確認の手順と運用手順

守る作法:

- 新規Markdownを作らない。既存の生きた文書4点＋各READMEを更新する
- データ（225Labo等）、秘密情報（APIパスワード）、口座残高・
  約定履歴の生ログはコミットしない
- 戦略検証は仮説を先に書き、パラメータは事前に絞り、試行回数を
  数えて多重検定の割引を明記する。候補でなければ「候補なし」と書く
- 変更は branch + PR（`feat/**` `fix/**` `docs/**` `chore/**` は
  PR自動作成＋auto-merge基本オン。CI通過でマージされるので、
  レビュー前に止めたいPRは auto-merge を解除する）
- Python環境は uv（`uv sync`、`uv run ...`）。提出前に `make ci`
  （ruff lint / format チェック + pytest）を全部通す
- 実発注はしない。APIは検証環境（18081）が既定で、本番接続と
  実弾はフェーズ5の開始条件を満たしてから。LLMに直接発注させない

## 構成

- `backtest/` — バックテスト基盤。戦略は共通インターフェース
  （目標ポジション -1 / 0 / +1 を返す）で実装し、コスト・スリッページ込み、
  in-sample / out-of-sample 分離で評価する
- `strategies/` — ルールベース／機械学習／LLMシグナルの戦略実装。
  バックテストと実発注で同じコードを使う
- `live/` — 三菱UFJ eスマート証券 kabuステーションAPI による発注。
  リスク管理層（最大枚数・日次損失上限・キルスイッチ・建玉照合）を分離し、
  LLMは直接発注しない
- `docs/` — 生きた文書4点のみ: `roadmap.md`（現状・計画・ゲート）、
  `research-log.md`（バックテスト・戦略研究の記録、時系列で追記）、
  `broker-and-account.md`（証券会社・口座・手数料・入金）、
  `data-sources.md`（データ入手・蓄積）。
  作業のたびに新規Markdownを作らず、既存文書を更新・追記する

## 原則

- 秘密情報（APIパスワード等）はリポジトリに入れない。
  Windows側のローカル設定のみで管理し、`.gitignore` で明示的に除外する
- 有償データの生データ、口座残高・約定履歴の生ログはコミットしない
- 変更は branch + PR 経由。`main` への直接 push はしない
  （`feat/**` `fix/**` `docs/**` `chore/**` ブランチは Actions が PR を自動作成）
- テストをちゃんと書く。CI（ruff の lint / format チェック + pytest）は
  GitHub Actions とローカルの両方で回す。Python環境は uv で管理する
  （初回のみ `uv sync` で依存を入れる。実行は `uv run ...`）。
  ローカルは `make ci`、整形は `make format`。
  CI が通った PR は自動マージの対象にする
- 実発注の前に必ず検証環境（kabuステーションAPI ポート18081）と
  ペーパートレードを通す

## 状態（2026-12-28）

- 会社制約：個別株禁止・指数のみ可
- 三菱UFJ eスマート証券の証券口座・先物口座とも開設済み。
  指数ETF約定済み、Professionalプラン有効化済み（2026-12-28）。
  kabuステーションAPIクライアント実装済み、実機確認は未了
- 対象指数は日経225/TOPIX/海外指数、時間軸は日足＋分足・時間足
  （超短期は対象外）。資金・許容損失は未決定
- 実弾候補はまだない。2026-12-28に評価方法を直し（想定元本一定、
  ロール補正、信頼区間つきゲート）、ゲート通過は0/118。
  その後の改善案2つ（買い持ち＋トレンド×ボラティリティ、
  夜間だけ保有）も不通過。
  ボラティリティ調整の改善幅は誤差の範囲、分足戦略は24試行すべて
  コスト込みマイナス
  （詳細: `docs/research-log.md`）
- 不足証拠金自動振替は使わない。証拠金不足はロスカットで止める

詳細は `docs/` を参照。

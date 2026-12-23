# 指数先物 自動取引・バックテスト試作（2026-12-23）

会社の制約でインデックスのみ、という前提。まず「手法を同じ土俵で比べる仕組み」と
「発注できる証券会社」を分けて考える。バックテストが良くても発注経路がなければ
実運用できないし、逆も同じ。

## 結論（証券会社）

国内の株価指数先物を自作プログラムで自動発注するなら、現実的な候補は3つ。

| 会社 | 経路 | 先物 | 制約 |
|---|---|---|---|
| 三菱UFJ eスマート証券（旧auカブコム） | kabuステーションAPI（REST/WebSocket、localhost） | 日経225マイクロ/ミニ/ラージ、TOPIX等 | Windowsアプリ「kabuステーション」常時起動が必須。Professionalプラン適用条件（先物・オプション口座開設＋直近の約定実績）あり。自作プログラムのみ利用可 |
| 楽天証券 | MarketSpeed II RSS（Excel関数＋VBA） | 株価指数先物・オプション対応（マイクロ含む、公式FAQ・2026-11-06関数一覧で確認。ただし別FAQに旧RSSと思われる「対応していません」記述があり開設前に要一文確認） | Windows＋Microsoft Excel必須。Pythonから直接は叩けない（Excel経由） |
| インタラクティブ・ブローカーズ証券（IBSJ） | TWS API（Python等）＋IB Gateway/TWS常駐 | 日経225/TOPIX先物、海外指数先物も | マーケットデータは別途購読。国内証券会社と税務・報告書の扱いが違う点は要確認。会社の取引報告ルールに合うか先に確認 |

注意点：

- SBI証券の「先物・オプションAPI」は登録済み外部ツール経由のみで、自作プログラムから
  直接は接続できない。しかも2026-10-27更新の公式告知で全サービス一時停止中。
  https://www.sbisec.co.jp/ETGate/WPLETmgR001Control?OutSide=on&getFlg=on&burl=search_op&cat1=op&cat2=service&dir=service&file=op_service_05.html
- サクソバンク証券OpenAPIは自動売買可だが、東証・大阪取引所データ（Japan 225含む）は
  OpenAPIで取得できない。日経先物目的には不適。海外指数CFD/先物なら別途検討。
  https://openapi.help.saxo/hc/en-us/articles/41433987796253-Can-clients-of-Saxo-Bank-Securities-Japan-use-OpenAPI
- 立花証券e支店APIは株式中心で、先物の発注機能は確認できない（先物は銘柄マスタのみ）。
- CFD（IG証券、GMOクリック等）は「先物」ではない。会社のルールで指数CFDが許容されるか、
  税区分・スプレッド・金利調整額が先物と違う点を分けて判断する。

手数料・証拠金の目安（日経225マイクロ、1枚）：

- 取引単位は日経平均×10円、呼値5円＝1ティック50円。
  https://www.jpx.co.jp/derivatives/products/domestic/225micro-futures/01.html
- 三菱UFJ eスマート／楽天とも手数料11円/枚（片道、税込）。
  https://kabu.com/item/fop/f_detail.html
  https://www.rakuten-sec.co.jp/web/fop/futures/commission/
- 必要証拠金は変動する。楽天の2026-12-21更新ではマイクロ1枚44,397円。
  ただし証拠金＝リスク上限ではない。日経が1,000円動けばマイクロ1枚で±10,000円。

## まず確認すべき会社のルール

「インデックスのみ」以外に、次が手法と証券会社を決める。口座開設前に確認する。

1. 売り建て（ショート）可否、オーバーナイト保有可否、保有期間の下限・上限
2. 海外指数（S&P500、Nasdaq等）と海外証券会社（IBSJ/IBLLC）の可否
3. 指数CFD・オプションの可否（先物だけか）
4. 事前承認・取引報告の要否、指定証券会社や報告書提出の要否
5. 自動売買プログラム利用そのものの可否（証券会社側も自作限定などの規約あり）

## バックテストの仕組み（このフォルダ）

```
データ(CSV) ──> 戦略(目標ポジション -1/0/+1) ──> エンジン ──> 指標
                    ├ ルール: ゴールデンクロス / ドンチャン / RSI
                    ├ 機械学習: ウォークフォワード学習
                    └ LLM: オフライン生成したシグナルCSV
実行系（将来）: 同じ目標ポジションを kabu / IBKR / RSS アダプタへ
                ＋リスク層（最大枚数・日次損失上限・キルスイッチ・建玉照合）
```

設計上の約束：

- **先読み禁止**：t日終値で決めたシグナルはt+1日から効く（エンジンで1本ずらす）。
- **コスト必須**：手数料＋スリッページ（既定1ティック/片道）。結論が
  スリッページ2倍で崩れる戦略は捨てる。
- **パラメータ選択はアウトオブサンプルで**：スイープ結果はOOS損益順に並べる。
  インサンプルの最良セルを選ぶのは過学習そのもの。近傍パラメータでも
  似た結果になる「台地」を探し、一点だけ光る組み合わせは疑う。
- **機械学習はウォークフォワード**：過去で学習→次の区間を予測、を繰り返す。
  ラベル期間とテスト区間の間にエンバーゴ（隙間）を入れる。
- **LLMの過去バックテストは原則リークする**：LLMは学習時点で過去のニュースや
  相場結果を知っている可能性がある。過去期間でLLMに判断させた成績は
  証拠にならない。LLM戦略の検証は、判断時点の入力（ニュース・価格）を
  固定して記録するフォワード（ペーパー）運用か、学習カットオフ後の
  期間に限る。LLMには直接発注させず、構造化シグナル
  （方向・確信度・根拠・入力スナップショットのハッシュ）を出させ、
  決定的なリスク層が枚数を決める。

## 使い方

```bash
cd ~/workspace/index-futures-backtest
python3 backtest.py demo --out results          # 合成データで動作確認（成績に意味なし）
python3 backtest.py run  --csv data/nikkei.csv --strategy golden_cross --params '{"fast":5,"slow":25}'
python3 backtest.py run  --csv data/nikkei.csv --strategy ml_walk_forward
python3 backtest.py run  --csv data/nikkei.csv --strategy llm_signal --signal-csv data/llm.csv
python3 backtest.py sweep --csv data/nikkei.csv  # ゴールデンクロスのパラメータ比較（IS/OOS）
```

CSV形式：`date,close` 必須、`open,high,low,volume` 任意。
LLMシグナルCSV：`date,signal`（-1〜1、その日の終値後に判断したもの）。

主なオプション：`--contract nikkei225_micro|nikkei225_mini|nikkei225_large|topix_mini`、
`--capital`（配分するリスク資金。証拠金ではない）、`--contracts`（枚数）、
`--slippage-ticks`、`--long-only`（売り建て禁止の場合）。

## データの入手先

- 日足で十分なら、まず指数（日経平均）日足で手法をふるいにかけるのが安い。
  ただし指数≠先物：夜間セッション、限月交代（ロール）、ベーシスが入らないため、
  最終検証は先物の実データで行う。
- J-Quants API（JPX総研、個人向け）：先物四本値はPremiumプラン
  （月16,500円、2025-05時点の公表）。指数四本値はStandard（月3,300円）以上。
  先物の分足は提供されていない。
  https://www.jpx.co.jp/corporate/news/news-releases/6020/20250505-01.html
  https://jpx-jquants.com/ja/help/data
- JPXの有料ヒストリカル（四本値・1分足・歩み値、CSV）はJ-Quants DataCube経由。
  https://www.jpx.co.jp/markets/paid-info-derivatives/historical/01.html
- 証券会社の取引ツール（kabuステーション／MarketSpeed II）からチャートデータを
  書き出す方法もある。利用規約上の保存・利用範囲を確認する。

分足デイトレードをやるならデータ費とスリッページが支配的になる。
日足スイングならデータは安く、夜間ギャップと証拠金管理が論点になる。
どちらを想定するかで設計が変わる。

## 実運用に進む場合の段階

1. 実データでバックテスト（OOS・コスト2倍・パラメータ台地を確認）
2. ペーパー運用：シグナルと仮想約定を記録し、バックテストとの乖離を見る
3. マイクロ1枚で実弾：最大枚数・日次損失上限・異常時全決済を先に実装
4. 建玉・注文状態の照合（証券会社側の建玉が正）、限月ロール、SQ日、
   祝日取引、夜間セッション、証拠金不足時の挙動を運用手順にする

自動取引は「儲かる戦略」より先に「暴走しない仕組み」が要る。
二重発注、再起動後の建玉誤認、API停止中のポジション放置が典型的な事故。

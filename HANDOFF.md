# HANDOFF — Mac で Muse 2016 (MU-02) を eegstate に繋ぎ、Phase 0 の検証を通す

これは Claude Code (以下「あなた」) への作業指示書。人間 (以下「オーナー」) が隣にいて、Muse を被る・目を閉じる・噛みしめる等の物理操作はオーナーがやる。あなたは環境構築・実行・ログ確認・診断・報告を担当する。

## 0. 背景 (3 行)

- `eegstate/` は Muse の生 EEG 4ch (TP9 / AF7 / AF8 / TP10, 256 Hz) を LSL で受けて、まばたき・噛みしめ・目閉じ・RELAX/NEUTRAL/FOCUS を判定するリアルタイムモニタ。
- 最終目的は「脳波 + 視線 + 心拍で AI エージェントに命令する」卒業制作。今日は Muse が本当に使えるかを白黒つける **Phase 0**。
- コードはシミュレータで検証済み。実機では **閾値と電極の当たり方** が未知。今日はそれを測る日で、検出ロジックを書き換える日ではない。

## 1. 今日のゴール (合格条件)

| # | 確認項目 | 合格 | 不合格なら |
|---|---|---|---|
| G1 | `muselsl list` に Muse が出る | 名前 `Muse-XXXX` が表示 | §6-A |
| G2 | `muselsl stream` が繋がり、`check` にデータが届く | 実効 ≈256 Hz、最大ギャップ < 0.1 s | §6-B |
| G3 | 電極品質 | TP9・TP10 が「良」(AF7/AF8 は「可」でも可) | §6-C |
| G4 | **目閉じ検出 (最重要)** | 目を閉じて 3 秒以内に `EVENT eyes_closed`、開けて 2 秒以内に `eyes_open`。3 回中 3 回 | §6-D |
| G5 | 噛みしめ検出 | 5 回中 4 回以上 `EVENT jaw`、普通に座っている 60 秒で誤検出 0 | §6-E |
| G6 | まばたき検出 | 意図的なまばたき 5 回中 4 回以上、二回まばたきで `double_blink` | §6-E |
| G7 | 5 分間の連続動作 | 切断なし、バッテリー残量を控える | §6-B |
| G8 | 録音とキャリブレーションが保存されている | `data/` に CSV と `calib.json` | — |

G4 が通れば計画は進む。G4 が電極を直しても通らない場合はオーナーに「α 波が出にくい体質の可能性」として報告し、噛みしめ・まばたき中心の設計に倒す判断を仰ぐ。

## 2. 環境

- Mac (Apple Silicon)。Bluetooth 内蔵で OK、ドングル不要。
- Python は **3.10〜3.12** を使う (muselsl の推奨。3.13 は依存が入らない可能性がある)。`python3 --version` で確認し、無ければ `brew install python@3.12` か `uv python install 3.12`。
- 必ず venv を切る (`pip install --break-system-packages` は使わない)。
- 日本の商用電源: 東日本 50 Hz (`--notch 50`, 既定)、西日本 60 Hz (`--notch 60`)。オーナーに所在地を聞いて決める。

## 3. セットアップ

```bash
cd <このフォルダ>
python3.12 -m venv .venv          # 3.10〜3.12 ならどれでも
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt   # numpy scipy scikit-learn joblib pyqtgraph PyQt6 pylsl
pip install muselsl               # Muse ↔ LSL ブリッジ (bleak バックエンド, Mac ネイティブ)
mkdir -p data logs
```

確認:
```bash
python -c "import pylsl, PyQt6, pyqtgraph, sklearn; print('ok', pylsl.__version__)"
python tests/test_headless.py -q            # → "OK seed 0" が出ればエンジンは正常
python -m eegstate monitor --source sim --duration 45 --interval 5 \
  --sim-script "22:eyes_on,27:eyes_off,31:jaw,34:double_blink,40:focus"
```
最後のコマンドで `EVENT eyes_closed` / `eyes_open` / `jaw` / `double_blink` / `state:FOCUS` が出れば、環境は実機を受け入れる準備ができている。

## 4. 実機の手順

### 4-1. Muse を見つける (G1)
オーナーに頼む: 「Muse の電源ボタンを長押しして、LED が点滅する状態にしてください。スマホの Muse アプリは終了してください (Muse は 1 台にしか繋がりません)」。

```bash
muselsl list
```
初回は macOS が「"ターミナル" が Bluetooth を使用しようとしています」と聞いてくる。オーナーに **許可** を頼む。拒否されていた場合は §6-A。

### 4-2. ストリームを立てる (G2)
`muselsl stream` は前面で動き続けるので、バックグラウンドで起動してログを見る:
```bash
nohup muselsl stream > logs/muselsl.log 2>&1 &
echo $! > logs/muselsl.pid
sleep 8; tail -n 20 logs/muselsl.log
```
`Connected` と `Streaming EEG...` 相当の行が出れば OK。名前が複数ある場合は `muselsl stream --name Muse-XXXX`。
終了時は `kill $(cat logs/muselsl.pid)`。

### 4-3. 接続と品質 (G2, G3)
オーナーに頼む: 「Muse を被ってください。額のバンドは眉の上、耳の後ろのゴムが肌に密着するように。被る前に、指を水で軽く湿らせて額の金属部分と耳のゴムを一度なでてください」。

```bash
python -m eegstate check --source lsl --duration 10
```
見るところ: 実効 Hz、最大ギャップ、各 ch の std と「良/可/不良」、α 帯 (alpha) が TP9/TP10 で θ・β より高めか。
不良があれば §6-C を 2〜3 回まで試す。

### 4-4. 目閉じ・噛みしめ・まばたき (G4〜G6)
あなたは GUI を見られないので、**テキストの `monitor` で確認する**。別ターミナルで GUI も開いてオーナーに見せると会話が速い:
```bash
# あなた用 (ログに残す)
python -m eegstate monitor --source lsl --interval 1 --events-log logs/events_$(date +%Y%m%d_%H%M).jsonl
# オーナー用 (別ターミナル, 任意)
python -m eegstate view --source lsl
```
手順 (あなたが口頭で誘導し、時刻をメモする):
1. 「最初の 20 秒は目を開けて、画面の一点をぼんやり見て、動かないでください」→ `BL` が 100% になるまで待つ。
2. 「目を閉じてください」→ 3 秒以内に `EVENT eyes_closed` が出るか。5 秒後「開けてください」→ `eyes_open`。これを 3 回。
3. 「1 秒くらいグッと噛みしめてください」× 5 回 (間隔 3 秒以上)。
4. 「意識して 1 回まばたき」× 5 回、「素早く 2 回まばたき」× 3 回。
5. 「60 秒、普通に座っていてください (スマホを見ていて OK)」→ 誤検出 (指示していない jaw / eyes_closed) を数える。

結果は JSONL とあなたのメモを突き合わせて §8 の表に埋める。

### 4-5. 録音 (G8, 後日の再生・調整用)
```bash
python -m eegstate record --source lsl --out data/rec_$(date +%Y%m%d)_baseline.csv --duration 120
```
録音中にオーナーに「0〜40 秒 開眼安静、40〜60 秒 閉眼、60〜90 秒 開眼安静、90〜100 秒 噛みしめ 3 回、100〜120 秒 まばたき 5 回」をやってもらい、その時刻を `data/rec_*_notes.md` に書く。
再生は `python -m eegstate monitor --source replay --file data/rec_...csv`。

### 4-6. 本人キャリブレーション (G8)
```bash
python -m eegstate calibrate --source lsl --out data/calib.json
```
約 3 分。画面の指示をそのまま読み上げる。終了時の「差 n σ」を控える (目閉じ ≥ 2σ、集中/リラックス ≥ 1σ が目安)。
以後は `--calib data/calib.json` を付けて起動する。LDA の正解率が 60% 未満ならキャリブはやり直し (姿勢・電極を直してから)。

### 4-7. 5 分耐久 (G7)
```bash
python -m eegstate monitor --source lsl --duration 300 --interval 30 --calib data/calib.json
```
品質が途中で「不良」に落ちる・サンプルが止まる・muselsl のログに `Disconnected` が出たら時刻を記録。

## 5. やること / やらないこと

やる:
- 閾値の調整は **`eegstate/processing.py` の `Config` の数値だけ** を触る (下表)。変えた値と理由を報告に書く。
- ログ・録音・calib は全部 `data/` と `logs/` に残す (消さない)。
- 詰まったら同じ手順を 3 回以上繰り返さず、§6 を見て、それでも駄目ならオーナーに状況を説明して指示を仰ぐ。

やらない:
- 検出ロジック (`_hop`, `_scan_blinks`, 状態機械) の書き換え。データを見て提案はしてよいが、今日は実装しない。
- `pip install --break-system-packages`、`sudo`、システム Python への直接インストール。
- Muse を分解・改造する指示 (AUX 電極の改造は別フェーズ)。
- オーナーの脳波データを外部に送る。クラウド、SaaS、ペースト系サービス、全部禁止。ファイルはこの Mac の `data/` から出さない。

調整してよいパラメータ (`Config`):

| 症状 | パラメータ | 既定 | 動かし方 |
|---|---|---|---|
| 目閉じが点かない (α が弱い) | `eyes_closed_z` / `eyes_closed_min_log_inc` | 1.5 / 0.477 | 1.0 / 0.3 まで下げる。それでも駄目なら calibrate で実測閾値にする |
| 目閉じがリラックスで誤爆 | 同上 | | 上げる (2.0 / 0.6) |
| 噛みしめが拾えない | `jaw_k` | 3.5 | 2.5 まで下げる |
| 噛みしめが誤爆 (首を動かした等) | `jaw_k` / `jaw_min_hops` | 3.5 / 2 | 5.0 / 3 |
| まばたきが拾えない | `blink_k` / `blink_min_uv` | 6.0 / 60 | 4.0 / 40 |
| まばたきが二重に出る | `blink_refractory_s` | 0.25 | 0.35 |
| 状態がチラつく | `state_dwell_s` / `eng_tau_s` | 5.0 / 8.0 | 8.0 / 12.0 |
| 全体に「不良」判定が厳しすぎる | `ok_std_uv` / `noisy_std_uv` | 60 / 150 | 80 / 200 (生波形の std を見てから) |

## 6. トラブルシュート

**A. `muselsl list` に何も出ない / Bluetooth エラー**
1. システム設定 → プライバシーとセキュリティ → Bluetooth → ターミナル (または使っているアプリ) を ON。変更後はターミナルを再起動。
2. Muse の LED が点滅 (ペアリング待ち) になっているか。点灯しっぱなしは他に繋がっている → スマホの Muse アプリを終了、Mac の Bluetooth 設定からも Muse を削除。
3. Muse の電源を入れ直して 10 秒以内に `muselsl list`。Muse は接続待ちが長いと自動で切れる。
4. バッテリー切れの可能性。30 分充電してから再試行 (充電中は Bluetooth に出ない)。
5. それでも駄目なら `muselsl list --backend bleak` を明示、`pip show bleak` でバージョン確認、`pip install -U muselsl bleak`。

**B. `check` が「データが 1 サンプルも来ません」 / 途中で止まる**
1. `tail logs/muselsl.log`。`Disconnected` なら Muse を近づける (1 m 以内)、Mac と Muse の間に体を挟まない。
2. `pylsl` の import エラーなら `pip install -U pylsl` (1.16 以降は liblsl 同梱の universal2 wheel)。古い環境で liblsl が無いと言われたら `PYLSL_LIB` 環境変数で dylib を指す。
3. 実効 Hz が 256 から大きくずれる・ギャップが 0.5 s 超なら Bluetooth の混雑。Wi‑Fi を 5 GHz に、他の BLE 機器を切る。
4. ストリームは見つかるがチャンネルが 4 未満: `python -c "from eegstate.sources import LSLSource as L; s=L(); s.start(); print(s.info())"` でラベルと idx を確認して報告。

**C. 電極が「不良」**
- フラット (std が 1 µV 未満): 電極が浮いている。その耳側のゴムを押し当てる、バンドを 1 段きつく、髪を電極から避ける。
- 暴れ (std が 150 µV 超 / 振り切れ): 接触が不安定。皮膚と電極を湿らせる (水で可、アルコールは逆効果)、動かずに 10 秒待つ (乾式電極は馴染むまで時間がかかる)、額の油分を拭く。
- 片耳だけ不良のまま: 位置を 1 cm 前後にずらす。耳の後ろの骨の上ではなく、柔らかい所に当てる。
- 3 回直しても片耳が不良なら、そのまま G4 に進む (片方の耳が「良」なら目閉じ判定は動く)。報告に残す。

**D. 目閉じが検出されない**
1. `monitor` の `α比z` 列を見る。目を閉じたときに +1.5 以上に上がるか。
   - 上がるが遅い: 正常範囲。`eyes_closed_enter_s` は触らず、オーナーに「閉じて 3 秒待って」と伝える。
   - +0.5〜1.5 しか上がらない: `eyes_closed_z` を 1.0、`eyes_closed_min_log_inc` を 0.3 に下げて再試行。
   - ほぼ上がらない: 耳の電極品質を再確認 (§6-C)。両耳「良」で上がらないなら、calibrate を実行して実測で閾値を作る。それでも「差」が 1σ 未満なら、α が出にくい人の可能性 → 報告して判断を仰ぐ。
2. ベースライン (最初の 20 秒) の最中に目を閉じていなかったか確認。閉じていた場合は `monitor` を再起動 (または GUI で `r`)。

**E. 噛みしめ・まばたきの検出不良**
- 噛みしめが出ない: `monitor` 実行中に噛んでもらい、TP9/TP10 の生波形 std が跳ねるかを `check` で見る (`--duration 5` を噛みしめ中に)。跳ねているのに出ないなら `jaw_k` を下げる。
- 噛みしめが勝手に出る: 首・顎の動き、会話、ガムが原因。会話中の誤検出は仕様として報告 (後で「会話中は無効」のゲートを入れる)。
- まばたきが出ない: AF7/AF8 の品質を見る。「不良」なら額の位置と湿り。良なのに出ないなら `blink_k` を下げる。
- まばたきが二重: `blink_refractory_s` を 0.35 に。

**F. GUI (`view`) が落ちる / 真っ黒**
- `QT_QPA_PLATFORM` が設定されていないか確認 (`unset QT_QPA_PLATFORM`)。
- PyQt6 の import エラーなら `pip install -U PyQt6 pyqtgraph`。
- GUI が駄目でも `monitor` で Phase 0 は完遂できる。GUI は後回しにしてよい。

## 7. 既知の仕様 (バグではない)

- 最初の 20 秒は「ベースライン中」で状態判定しない。その間は開眼安静が前提。
- 目閉じ中・噛みしめ中・まばたき直後は、集中度の平滑値と状態を凍結する (汚染防止)。
- RELAX / FOCUS は 5 秒の滞留で切り替わる。瞬時に変わらないのは意図。
- 「眠気?」は実験的。出ても出なくても今日は評価しない。
- まばたき・噛みしめの実体は眼電・筋電であって脳波ではない。報告や説明でそう書くこと。

## 8. 完了報告のフォーマット

`data/REPORT_YYYYMMDD.md` に書き、オーナーにも口頭で要点を伝える。

```
## 環境
- macOS / Python / muselsl / pylsl / PyQt6 のバージョン
- Muse: 名前 Muse-XXXX, 接続までの時間, 商用電源 50/60

## 合格表
| G1 | ○/× | メモ |
| G2 | ○/× | 実効 Hz, 最大ギャップ |
| G3 | ○/× | 各 ch の std と品質 (最終的に安定した値) |
| G4 | ○/× | 3 回の検出遅延 (秒), α比z の開眼/閉眼の値 |
| G5 | ○/× | 5 回中 n 回, 60 秒の誤検出数 |
| G6 | ○/× | 5 回中 n 回, double_blink の成否 |
| G7 | ○/× | 切断回数, 開始/終了時のバッテリー (Muse アプリで見られる) |
| G8 | ○/× | ファイル一覧 |

## 変更したパラメータ
- Config.xxx: 既定 → 新値 (理由)

## calibrate の出力
- 目閉じ 差 n σ / 集中-リラックス 差 n σ / LDA 正解率

## 所見と次の一手 (3 行以内)
- 例: 目閉じは安定、噛みしめは会話で誤爆、α比の閾値は 1.2 が良さそう
```

## 9. 最初にオーナーへ言うこと

「これから 30〜40 分で、Muse が Mac に繋がるか、目を閉じたのを検出できるかを確認します。指示したタイミングで、目を閉じる・噛みしめる・まばたきをしてもらいます。途中で電極の位置を直してもらうことがあります。脳波データはこの Mac から外に出しません。」

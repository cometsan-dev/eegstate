# Noha — Muse 2016 (MU-02) リアルタイム脳波状態モニタ

名前の由来: 脳波 (のうは) → Noha。目標はできるだけ脳波で操作すること。
パッケージ・コマンドは当面 `eegstate` のまま (`python -m eegstate ...`)。Phase 0 が終わったら `noha` に改名する予定。

Muse を被って PC に繋ぐと、**今どの状態か** が 1 画面で見える。

- 生波形 4ch (TP9 / AF7 / AF8 / TP10) と電極ごとの品質 (緑/黄/赤)
- 帯域パワー (δ θ α β γ)
- 指標の 60 秒履歴: α比 (目閉じ), 集中度 β/(α+θ), θ指標 (眠気・実験的)
- 状態: **RELAX / NEUTRAL / FOCUS** (5 秒のヒステリシス付き) と **目閉じ**
- イベント: まばたき / まばたき×2 / 噛みしめ / 噛みしめ×2 / 目を閉じた・開けた

Muse が届く前でも **シミュレータ** で全部動くので、先にパイプラインを触っておける。

```
eegstate/
  processing.py   フィルタ・帯域パワー・検出器・状態推定 (GUI 非依存。次の「操作」層はこれを使う)
  sources.py      入力: LSL / CSV 再生 / シミュレータ
  dashboard.py    PyQtGraph の画面
  cli.py          view / monitor / check / record / calibrate
tests/            シミュレータでの自動テスト
HANDOFF.md        Claude Code に実機検証を任せるときの作業指示書
IDEAS.md          発見と操作のアイデアのメモ
AGENTS.md         このリポジトリで作業する AI エージェントへの決まり (名前タグ・データの扱い・Muse の繋ぎ方)
WINDOWS.md        Windows で Muse・マイクラ操作を動かす手順 (Mac の処理はそのまま、Windows のときだけ tools/win_compat.py に切り替わる)
PRESETS.md        人ごとのプリセットと学習機 (脳波で方向を当てる) の使い方。例はワイ君
NEURO.md          マイクラを遊びながら、押したキーで脳波の学習機を育てる (tools/neuro_play.py・tools/win_neuro.bat)
```

## セットアップ (Windows 想定)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Muse 実機は **BlueMuse** (https://github.com/kowalej/BlueMuse) を入れて、BlueMuse で Muse を見つけて
"Start streaming" → LSL に `type=EEG` のストリームが出る。それを本ツールが読む。
(Mac/Linux は `pip install muselsl` → `muselsl stream` でも同じ)

## まず動かす (Muse 不要)

```
python -m eegstate view --source sim
```

キー: `1/2/3/4` relax / neutral / focus / drowsy、`c` 目閉じ切替、`b` まばたき、`d` 二回まばたき、
`j` 噛みしめ、`n` 自然まばたきの切替、`5-8` 電極不良の切替、`a` 縦軸オート、`r` ベースライン取り直し、`q` 終了。

最初の 20 秒は「ベースライン中」。この間の状態を「中立・開眼・安静」とみなして閾値を決める。

## Muse が届いたら (Phase 0 のチェック)

Mac: `pip install muselsl` → `muselsl list` → 別ターミナルで `muselsl stream`。Windows: BlueMuse で Start streaming。
Claude Code に任せるなら **HANDOFF.md** を渡す (合格条件・手順・トラブルシュート入り)。

```
python -m eegstate check   --source lsl            # 接続・品質・帯域パワーを 8 秒で確認
python -m eegstate monitor --source lsl            # GUI 無しで状態とイベントを標準出力に (エージェント/SSH 向け)
python -m eegstate view    --source lsl            # ダッシュボード
python -m eegstate view    --source lsl --notch 60 # 西日本は 60
```

`--events-log events.jsonl` を付けると、どのコマンドでもイベントが 1 行 1 JSON で追記される。
`monitor --source sim --sim-script "22:eyes_on,27:eyes_off,31:jaw,34:double_blink,40:focus"` でシミュレータに台本を流せる。

合格ライン:
1. `check` で TP9 / TP10 が「良」。「不良」なら耳のゴム電極の接触 (水で少し湿らすと改善する)
2. `view` で目を閉じて 2 秒以内に「目閉じ」が点く。点かなければ `r` でベースラインを取り直してもう一度
3. 噛みしめで「噛みしめ」、まばたきで「まばたき」がイベントに出る

## 本人用キャリブレーション (約 3 分、推奨)

```
python -m eegstate calibrate --source lsl --out calib.json
python -m eegstate view --source lsl --calib calib.json
```

開眼安静 30s → 閉眼 20s → リラックス 40s → 暗算 40s → まばたき → 噛みしめ、の順に指示が出る。
終わると `calib.json` (閾値) と `model.joblib` (3 状態 LDA) ができて、判定が「rules」から「lda」に変わる。
出力の「差 n σ」が目閉じで 2σ 以上、集中/リラックスで 1σ 以上あれば使える。

シミュレータでも流れを試せる: `python -m eegstate calibrate --source sim --scale 0.3 --out calib.json`

## 録音と再生

```
python -m eegstate record --source lsl --out rec.csv --duration 120
python -m eegstate view --source replay --file rec.csv
```

CSV は muselsl record と同じ列 (timestamps, TP9, AF7, AF8, TP10, …) なので、`muselsl record` の出力もそのまま再生できる。

## 判定の中身 (正直に)

| 表示 | 中身 | 信頼度 |
|---|---|---|
| まばたき | 額 2ch の低周波の大振幅 (眼電) | 高 |
| 噛みしめ | 耳の後ろ 2ch の 20–45Hz パワー急増 (筋電) | 高 |
| 目閉じ | 耳の後ろの α/(θ+β) が 3 倍以上 1.5 秒続く | 高 (α が弱い人は出ない) |
| RELAX / FOCUS | 全 ch の β/(α+θ) を 8 秒で平滑化、5 秒の滞留で切替 | 中 (本人キャリブで上がる) |
| 眠気? | θ/(α+β) の上昇 15 秒 | 低 (実験的) |

状態は「コマンド」ではなく「モード」として使う前提。瞬間的な合図はまばたき・噛みしめ・目閉じ。

## 次の層 (操作) への接続点

`StateEngine.snapshot()` が状態と直近イベントを返し、`StateEngine.events` に (時刻, 名前) が溜まる。
操作層はこれを 10Hz で読んで、視線 (Beam SDK) と合わせてコマンドにする。GUI には依存しない。

## テスト

```
python tests/test_headless.py                      # 検出器がシミュレータに反応するか
set QT_QPA_PLATFORM=offscreen && python tests/test_dashboard_offscreen.py out.png
```

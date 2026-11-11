# AGENTS.md — Noha (eegstate) で作業する AI エージェントへ

このリポジトリで作業するエージェント (Claude Code、Codex など) が守ること。細かい手順は HANDOFF.md・README.md・tools/README.md・IDEAS.md を読む。

## 返答
- オーナーへの返答は日本語。コード・コマンド・コミットメッセージは英語でよい。

## データの名前タグ (2026-11-11 オーナーの指示)
- 録ったデータ・プリセットには、**着けていた人の名前**を付ける。オーナーの名前は **sato**。
  - 方向の録音: `python tools/direction_cues.py --person sato` → `data/dir_<日時>_sato_*`
  - 解析結果: `logs/dir_<日時>_<名前>/`
  - プリセット: `data/presets/<名前>.json` (sato は `data/presets/sato.json`)
- 誰が着けているか分からないときは、録る前にオーナーに聞く。
- `logs/` 直下で名前の付いていないものは sato のデータ。`logs/guest/` は友達のデータ (logs/README.md)。

## 脳波データの扱い
- 脳波データ・ログは `data/`・`logs/` と、この非公開リポジトリ (`TakumiSatoDev/eegstate`) にだけ置く。ほかのクラウド・SaaS・ペースト系サービスには出さない (GitHub の非公開リポジトリは、オーナーの指示による例外)。
- sato 以外の人のデータは、本人の了解をオーナーに確かめてから入れる。
- ログ・録音・calib は消さない。試験用の偽データは `data/` に混ぜない。
- コミット・プッシュは、オーナーに頼まれたときだけ。

## Mac で Muse に繋ぐ
- Muse 2016 (MU-02、中古) `Muse-D7C4`。商用電源は東日本なので `--notch 50`。
- `muselsl` は Bluetooth を使うので、Claude Code のシェルから直接動かすと macOS に落とされる。**`tools/term.sh` で Terminal.app から起動する**。
  `tools/term.sh muselsl_<日時> muselsl stream --address 49692850-C4CC-A077-88B2-A09EE6DA1A6F --name Muse-D7C4 --retries 3 --acc --gyro`
  (ログ名は毎回変える。同じ名前だと前のログが空になる)
- `bitstring` は 5 未満 (5.0 だと muselsl が脳波を 1 サンプルも出さない)。1 回目の接続はよく失敗し、再試行で繋がる。
- パッケージは `.venv` に入れる。`sudo`・`pip install --break-system-packages`・システム Python への直接インストールはしない。

## 検出ロジック (HANDOFF.md §5)
- `eegstate/processing.py` の検出ロジック (`_hop`、`_scan_blinks`、状態機械) は書き換えない。閾値は `Config` の数値だけ。
- Muse を分解・改造する指示はしない (AUX 電極の改造は別フェーズ)。
- まばたき・噛みしめ・頭の動きは眼電・筋電・動きであって脳波ではない。「脳波で当たった」と言うのは、それらを除いても偶然より当たったときだけ (tools/direction_analyze.py の「脳波 (混ざり除く)」)。

## マイクラ操作
- 専用の起動構成「Noha 脳波操作 1.20.4」(Fabric 1.20.4、ゲームフォルダ `../minecraft`) を使う。オーナーはほかの用途 (PAL・MCMOD) にもマイクラを使っているので、**それらの起動構成・ワールド・mods・options.txt には触らない**。
- 入力は `python tools/gyro_look.py --send --preset <名前>` (sato なら `--preset sato`)。プリセットと学習機の手順は PRESETS.md。マウス・キーは Noha 用のマイクラが前面のときだけ送り、クリックはゲーム中 (カーソルが隠れている) のときだけ。
- `gyro_look.py` は Claude Code から起動する (アクセシビリティの許可がそちらにある)。起動直後は 2 秒頭を止め、8 秒噛みしめない (基準を取る)。

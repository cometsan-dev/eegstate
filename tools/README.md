# tools/

Phase 0 (HANDOFF.md) を Mac で回すための補助と、Muse から取れる要素を試す実験用ビューア。
どれも `eegstate/` の検出ロジックには手を入れず、LSL を読むか subprocess で呼ぶだけ。

## Mac で Muse に繋ぐ

Claude Code など、Info.plist に Bluetooth 利用の宣言が無いアプリの子プロセスから `muselsl` を動かすと、
macOS が SIGABRT で落とす。Terminal.app から起動すれば Terminal に権限が付いて動く。

```bash
tools/term.sh muselsl muselsl stream --name Muse-XXXX --acc --gyro   # Terminal.app で起動、logs/muselsl.log に記録
```

| ファイル | 役割 |
|---|---|
| `term.sh` | コマンドを Terminal.app の新しいウィンドウで実行し、出力を `logs/<name>.log`、PID を `logs/<name>.pid` に残す |
| `ble_scan.py` | BLE 機器を電波の強い順に一覧 / `--watch` で Muse が出た瞬間を記録 (muselsl list が空のとき用) |
| `muse_battery.py` | バッテリー残量 (stream を止めた状態で実行) |
| `contact_meter.py` | 電極の接触を 1 秒ごとに表示 (浮いている / 不安定 / OK) |

## Phase 0 の進行

| ファイル | 役割 |
|---|---|
| `phase0_session.py g4g6` | 目閉じ・噛みしめ・まばたき・60 秒静止を `say` で指示し、指示時刻とイベント時刻から遅延と回数を集計 |
| `phase0_session.py record` | 120 秒録音 + 指示時刻を `data/rec_*_notes.md` に記録 |
| `phase0_session.py calibrate` | `eegstate calibrate` の指示を読み上げ |
| `phase0_session.py analyze <dir>` | 後から再集計 |

## 見る・試す

| ファイル | 役割 |
|---|---|
| `spectrum_view.py` | パワースペクトル・スペクトログラム・α ピーク周波数 |
| `extras_view.py` | うなずき/首振り/首かしげ・傾き・噛みしめ左右・眉上げ・ウインク・視線左右・目閉じ・感情マップ (参考) |
| `fake_muse_lsl.py` | 台本どおりの動きを混ぜた偽の Muse (EEG/ACC/GYRO) を LSL に流す。実機なしの試験用 |

`extras_view.py` の要素は実体の多くが眼電・筋電・頭の動きで、脳波は目閉じ (α) と α ピークだけ。
感情マップ (額の左右 α 差) は根拠が弱く、お遊び扱い。

## 操作する (マイクラ)

| ファイル | 役割 |
|---|---|
| `gyro_look.py` | ジャイロで視点を動かす。頭を振る速さのうち、下限より遅い分は無視し、上限で頭打ちにして、倍率をかけて視点の角度にする。`--send` でマイクラが前面のときだけマウスの移動量を送る (それ以外は待機)。設定は `data/gyro_look.json` |
| `mc_inputs.py` | 噛みしめ (耳の筋電)・まばたき/二回まばたき (額の眼電)・頭の向きを取り出す部品。`gyro_look.py` が使う。頭を振っている間は数えない。起動直後の 8 秒で基準を取る |
| `direction_cues.py` | 前/後ろ/左/右/休み を声で合図し、そのキー (W/S/A/D) を押したまま「その方向に進むつもり」になってもらって、Muse の信号・キー・合図を `data/dir_<日時>_*` に録る (各 20 回・約 9 分) |
| `direction_analyze.py` | 上のデータで、方向がどれだけ当たるかを 脳波 / 眼電 / 筋電 / 頭の動き 別に、ブロックをまたいだ答え合わせと並べ替え検定で出す |
| `dir_decoder.py` | 学習機: 方向の録音で学習し、いまの脳波 (帯域の強さ) から 前/後ろ/左/右/休み を当てる。`gyro_look.py --dir-model` から使う |
| `new_preset.py` | 新しい人のプリセットを作る。Muse 本体の設定だけ引き継ぎ、集中ゲージと学習機は空にする |
| `win_compat.py` | Windows 版の部品 (マウス・キーの送信、前面の窓とゲームフォルダの判定、声、省電力の間引き止め、muselsl/BlueMuse のストリーム探し)。Windows のときだけ自動で使われる。手順は `../WINDOWS.md` |
| `neuro_play.py` | マイクラを普通に遊びながら、押したキー (W A S D Space 左クリック) を答えにして、その人の脳波の学習機を育てる。マイクラの上にオーバーレイ、F9 で学習機がキーを押す「脳波操作」。手順は `../NEURO.md` |
| `neuro_core.py` | `neuro_play.py` の中身 (帯域の特徴・混ざりの除外・キーごとのロジスティック回帰・正解率と偶然の採点)。画面やキーには触らない |
| `key_watch.py` | W A S D Space 左クリックと F7/F9/F10 だけを見る部品 (ほかのキーは見ない)。プログラムが送ったキーは除く (Windows) |
| `muse_autostream.py` | LSL のストリームが無ければ `muselsl stream` を起動し、つながるまで再試行、終わるときに止める |
| `event_decode.py` / `lag_scan.py` / `contact_diag.py` / `neuro_pretrain.py` | `neuro_play.py` の録音の解析: 押した瞬間の前後で当たるか (EEGNet も) / 時間のずれ / 電極が赤い原因 / 録音から学習機を作り直す。`../NEURO.md` §10〜12 |
| `notify_overlay.py` | ゲームの上に、クリックを素通りするお知らせを数秒出す |
| `mouse_delta.py` | カーソル位置を変えずに「マウスが動いた量」だけを送る部品。`--selftest` でカーソルが動かないことを確認、`--test-spin` でマイクラの視点が回るかを確認 |

```bash
python tools/mouse_delta.py --test-spin            # マイクラのワールドに入ると 右 90° → 戻る → 下 30° → 戻る
python tools/gyro_look.py                          # 試運転 (画面の中の照準だけ動く)
python tools/gyro_look.py --send                   # 本番
python tools/fake_muse_lsl.py --scenario look &    # 実機なしの試験 (gyro_look.py --lsl-name FakeMuse)
```

マウスの移動量を送るには、起動元のアプリにアクセシビリティの許可が要る (Claude Code から動かせば許可済み)。
マイクラは Noha 専用の起動構成「Noha 脳波操作 1.20.4」(Fabric 1.20.4) で起動する。ゲームフォルダは `../minecraft` (このリポジトリの外) で、
ほかの用途の起動構成 (PAL・MCMOD) とはワールドも設定も分かれている。マウスの移動量は、このゲームフォルダで動いているマイクラが
前面のときだけ送る (ほかのマイクラ・ランチャーには送らない)。`options.txt` は感度 100%・ウィンドウ表示・フォーカスが外れても一時停止しない、で用意した。
`gyro_look.py` は EEG も届いていれば、噛みしめている間は左クリックを押しっぱなし (ブロックを壊す)、二回まばたきで視点を水平に戻す、マイクラの窓の上に「正面の目印」(頭が正面からどれだけずれているか) を重ねる。左クリックは、ゲーム中 (カーソルが隠れている) のときだけ送る (メニューを開いているときに、画面の真ん中のボタンを押さないため)。
使い方の手順は [PRESETS.md](../PRESETS.md)。人ごとの設定は `data/presets/<名前>.json` (設定・ジャイロの向き・集中ゲージの較正・方向の学習に使う録音とメモ)。`python tools/gyro_look.py --send --preset sato` で読み込み、キーで変えた設定もそこに保存する。筋電・眼電の基準は付け直すたびに変わるので、起動のたびに取り直す。
マイクラの感度を既定の 100% から変えたら、`data/gyro_look.json` の `counts_per_deg` を合わせる (100% で 1° = 6.67)。

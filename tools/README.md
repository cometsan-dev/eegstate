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

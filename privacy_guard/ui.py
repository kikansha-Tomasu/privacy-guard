"""マルチモニター対応の警告オーバーレイとコンパクト管理パネルUI。"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import logging
import os
import platform
import subprocess
import threading
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Callable

import cv2
from PIL import Image, ImageTk

from .camera import CameraMonitorWorker, MonitorSnapshot
from .config import AppConfig
from .image_io import annotate_frame

logger = logging.getLogger(__name__)


def enable_dpi_awareness() -> None:
    """Windows環境でマルチモニター座標がDPIスケーリングでずれないようにする。"""
    if platform.system() != "Windows":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def minimize_console() -> None:
    """Windowsのコンソールウィンドウを最小化する。"""
    if platform.system() == "Windows":
        try:
            hwnd = ctypes.windll.kernel32.GetConsoleWindow()
            if hwnd:
                ctypes.windll.user32.ShowWindow(hwnd, 6)
        except Exception:
            pass


def get_monitor_rects(root: tk.Tk) -> list[tuple[int, int, int, int]]:
    """接続されている全モニターの (x, y, width, height) リストを返す。"""
    if platform.system() == "Windows":
        rects: list[tuple[int, int, int, int]] = []
        monitor_enum_proc = ctypes.WINFUNCTYPE(
            wintypes.BOOL,
            wintypes.HMONITOR,
            wintypes.HDC,
            ctypes.POINTER(wintypes.RECT),
            wintypes.LPARAM,
        )

        def _callback(_hmon, _hdc, rect_ptr, _lparam):
            r = rect_ptr.contents
            w = r.right - r.left
            h = r.bottom - r.top
            if w > 0 and h > 0:
                rects.append((r.left, r.top, w, h))
            return True

        try:
            ctypes.windll.user32.EnumDisplayMonitors(0, 0, monitor_enum_proc(_callback), 0)
            if rects:
                return rects
        except Exception as exc:
            logger.debug("EnumDisplayMonitorsに失敗したためプライマリ画面のみ使用します: %s", exc)

    return [(0, 0, root.winfo_screenwidth(), root.winfo_screenheight())]


def open_folder_in_explorer(path: str) -> None:
    """指定フォルダをOSのファイルマネージャで開く。"""
    os.makedirs(path, exist_ok=True)
    if platform.system() == "Windows":
        os.startfile(path)  # type: ignore[attr-defined]
    elif platform.system() == "Darwin":
        subprocess.Popen(["open", path])
    else:
        subprocess.Popen(["xdg-open", path])


class MultiMonitorAlertOverlay:
    """全モニター（またはプライマリモニター）を覆うフルスクリーン警告オーバーレイ。"""

    def __init__(
        self,
        root: tk.Tk,
        title_text: str,
        bg_color: str,
        multi_monitor: bool,
        on_snooze: Callable[[], None],
        on_pause: Callable[[], None],
    ) -> None:
        self._root = root
        self._title_text = title_text
        self._bg_color = bg_color
        self._multi_monitor = multi_monitor
        self._on_snooze = on_snooze
        self._on_pause = on_pause

        self._windows: list[tk.Toplevel] = []
        self._reason_labels: list[tk.Label] = []
        self._current_rects: list[tuple[int, int, int, int]] = []
        self._visible: bool = False
        self._build_windows(self._resolve_rects())

    def _resolve_rects(self) -> list[tuple[int, int, int, int]]:
        if self._multi_monitor:
            return get_monitor_rects(self._root)
        return [(0, 0, self._root.winfo_screenwidth(), self._root.winfo_screenheight())]

    def _on_overlay_keypress(self, event: tk.Event) -> None:
        keysym = (event.keysym or "").lower()
        if keysym == "escape":
            self._on_snooze()
        elif keysym == "p" or getattr(event, "keycode", None) == 80:
            self._on_pause()

    def _build_windows(self, rects: list[tuple[int, int, int, int]]) -> None:
        self.destroy()
        self._current_rects = list(rects)

        for x, y, w, h in rects:
            win = tk.Toplevel(self._root)
            win.withdraw()
            win.overrideredirect(True)
            win.attributes("-topmost", True)
            win.configure(bg=self._bg_color)
            win.geometry(f"{w}x{h}+{x}+{y}")

            container = tk.Frame(win, bg=self._bg_color)
            container.place(relx=0.5, rely=0.45, anchor="center")

            tk.Label(
                container,
                text=self._title_text,
                font=("Yu Gothic UI", 64, "bold"),
                fg="#FFFFFF",
                bg=self._bg_color,
            ).pack(pady=(0, 18))

            reason_lbl = tk.Label(
                container,
                text="",
                font=("Yu Gothic UI", 22),
                fg="#FFCDD2",
                bg=self._bg_color,
            )
            reason_lbl.pack()
            self._reason_labels.append(reason_lbl)

            controls = tk.Frame(win, bg=self._bg_color)
            controls.place(relx=0.5, rely=0.86, anchor="center")

            tk.Button(
                controls,
                text="30秒一時停止 (Esc)",
                font=("Yu Gothic UI", 12),
                fg="#FFFFFF",
                bg="#8E0000",
                activebackground="#B71C1C",
                activeforeground="#FFFFFF",
                relief="flat",
                padx=16,
                pady=8,
                cursor="hand2",
                command=self._on_snooze,
            ).pack(side="left", padx=8)

            tk.Button(
                controls,
                text="監視を一時停止 (P)",
                font=("Yu Gothic UI", 12),
                fg="#FFFFFF",
                bg="#5F0000",
                activebackground="#8E0000",
                activeforeground="#FFFFFF",
                relief="flat",
                padx=16,
                pady=8,
                cursor="hand2",
                command=self._on_pause,
            ).pack(side="left", padx=8)

            win.bind("<Button-1>", lambda _e, target=win: target.focus_force())
            win.bind("<KeyPress>", self._on_overlay_keypress)

            self._windows.append(win)

    def show(self, reason: str) -> None:
        if not self._visible:
            rects = self._resolve_rects()
            if rects != self._current_rects:
                self._build_windows(rects)

        for lbl in self._reason_labels:
            if lbl.cget("text") != reason:
                lbl.configure(text=reason)

        if not self._visible:
            for win in self._windows:
                win.deiconify()
                win.attributes("-topmost", True)
                win.lift()
            if self._windows:
                self._windows[0].focus_force()
            self._visible = True

    def hide(self) -> None:
        if self._visible:
            for win in self._windows:
                win.withdraw()
            self._visible = False

    def destroy(self) -> None:
        for win in self._windows:
            try:
                win.destroy()
            except tk.TclError:
                pass
        self._windows.clear()
        self._reason_labels.clear()


class PrivacyGuardApp:
    """メインの管理ウィンドウと監視ループUI。"""

    PREVIEW_WIDTH = 440
    PREVIEW_HEIGHT = 248
    UI_POLL_MS = 50

    def __init__(
        self,
        config: AppConfig,
        config_path: str,
        base_dir: str,
        worker: CameraMonitorWorker,
        minimize_on_start: bool | None = None,
    ) -> None:
        self._config = config
        self._config_path = config_path
        self._base_dir = base_dir
        self._worker = worker
        self._minimize_on_start = config.minimize_on_start if minimize_on_start is None else minimize_on_start

        enable_dpi_awareness()

        self._root = tk.Tk()
        self._root.title("Privacy Guard - 覗き見防止セキュリティ")
        self._root.resizable(False, False)
        self._root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._preview_enabled = tk.BooleanVar(value=config.show_preview_on_start)
        self._person_det_enabled = tk.BooleanVar(value=config.enable_person_detection)
        self._sim_var = tk.DoubleVar(value=config.similarity_threshold)
        self._confirm_var = tk.IntVar(value=config.alert_confirm_frames)
        self._hold_var = tk.DoubleVar(value=config.alert_hold_seconds)
        self._preview_photo: ImageTk.PhotoImage | None = None
        self._is_closing = False

        self._build_ui()
        self._overlay = MultiMonitorAlertOverlay(
            root=self._root,
            title_text=config.alert_title,
            bg_color=config.alert_color,
            multi_monitor=config.multi_monitor_alert,
            on_snooze=self._on_snooze_30s,
            on_pause=self._on_toggle_pause,
        )

    def _build_ui(self) -> None:
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        main = ttk.Frame(self._root, padding=12)
        main.grid(row=0, column=0, sticky="nsew")

        # ステータスヘッダー
        self._status_banner = tk.Label(
            main,
            text="初期化中...",
            font=("Yu Gothic UI", 14, "bold"),
            fg="#FFFFFF",
            bg="#2E7D32",
            pady=8,
            width=38,
        )
        self._status_banner.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))

        # 情報ラベル
        self._info_var = tk.StringVar(value="登録オーナー: - | FPS: - | 類似度: -")
        ttk.Label(main, textvariable=self._info_var, font=("Yu Gothic UI", 9)).grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(0, 8)
        )

        # アクションボタン群
        btn_frame = ttk.Frame(main)
        btn_frame.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(0, 8))

        self._pause_btn = ttk.Button(btn_frame, text="一時停止", command=self._on_toggle_pause, width=14)
        self._pause_btn.grid(row=0, column=0, padx=(0, 6), pady=2)

        ttk.Button(btn_frame, text="30秒一時停止", command=self._on_snooze_30s, width=14).grid(
            row=0, column=1, padx=6, pady=2
        )

        self._register_btn = ttk.Button(
            btn_frame, text="現在の顔をオーナー登録", command=self._on_register_face, width=20
        )
        self._register_btn.grid(row=0, column=2, padx=(6, 0), pady=2)

        ttk.Checkbutton(
            btn_frame,
            text="カメラプレビュー表示",
            variable=self._preview_enabled,
            command=self._on_toggle_preview,
        ).grid(row=1, column=0, sticky="w", pady=(6, 0))

        ttk.Checkbutton(
            btn_frame,
            text="背後・人体検知 (2人以上)",
            variable=self._person_det_enabled,
            command=self._on_toggle_person_det,
        ).grid(row=1, column=1, sticky="w", pady=(6, 0))

        ttk.Button(btn_frame, text="侵入者ログを開く", command=self._on_open_logs, width=20).grid(
            row=1, column=2, padx=(6, 0), pady=(6, 0)
        )

        # プレビュー領域
        self._preview_label = tk.Label(
            main,
            bg="#1E1E1E",
            fg="#CCCCCC",
            text="プレビューOFF（省リソース動作中）",
            font=("Yu Gothic UI", 10),
        )
        self._preview_label.grid(row=3, column=0, columnspan=2, pady=(4, 8))
        self._update_preview_visibility()

        # 設定調整セクション
        settings = ttk.LabelFrame(main, text="判定設定（リアルタイム反映）", padding=8)
        settings.grid(row=4, column=0, columnspan=2, sticky="ew")

        ttk.Label(settings, text="類似度しきい値:").grid(row=0, column=0, sticky="w")
        self._sim_value_lbl = ttk.Label(settings, text=f"{self._sim_var.get():.2f}", width=6)
        self._sim_value_lbl.grid(row=0, column=2, sticky="e")
        ttk.Scale(
            settings,
            from_=0.15,
            to=0.70,
            variable=self._sim_var,
            command=self._on_settings_changed,
            length=230,
        ).grid(row=0, column=1, padx=8, sticky="ew")

        ttk.Label(settings, text="連続検知回数:").grid(row=1, column=0, sticky="w", pady=(6, 0))
        confirm_spin = ttk.Spinbox(
            settings,
            from_=1,
            to=10,
            textvariable=self._confirm_var,
            width=8,
            command=self._on_settings_changed,
        )
        confirm_spin.grid(row=1, column=1, sticky="w", padx=8, pady=(6, 0))
        confirm_spin.bind("<FocusOut>", self._on_settings_commit)
        confirm_spin.bind("<Return>", self._on_settings_commit)

        ttk.Label(settings, text="警報維持秒数:").grid(row=2, column=0, sticky="w", pady=(6, 0))
        hold_spin = ttk.Spinbox(
            settings,
            from_=0.0,
            to=10.0,
            increment=0.5,
            textvariable=self._hold_var,
            width=8,
            command=self._on_settings_changed,
        )
        hold_spin.grid(row=2, column=1, sticky="w", padx=8, pady=(6, 0))
        hold_spin.bind("<FocusOut>", self._on_settings_commit)
        hold_spin.bind("<Return>", self._on_settings_commit)

        ttk.Button(settings, text="設定を保存", command=self._on_save_config, width=14).grid(
            row=1, column=2, rowspan=2, sticky="e", padx=(8, 0)
        )

        # メッセージバー
        self._feedback_var = tk.StringVar(value="準備完了")
        ttk.Label(main, textvariable=self._feedback_var, font=("Yu Gothic UI", 9), foreground="#555555").grid(
            row=5, column=0, columnspan=2, sticky="w", pady=(8, 0)
        )

    def _update_preview_visibility(self) -> None:
        if self._preview_enabled.get():
            self._preview_label.grid()
        else:
            self._preview_photo = None
            self._preview_label.configure(image="", text="")
            self._preview_label.grid_remove()

    def _on_toggle_preview(self) -> None:
        self._update_preview_visibility()

    def _on_toggle_person_det(self) -> None:
        enabled = bool(self._person_det_enabled.get())
        self._worker.update_config(enable_person_detection=enabled)
        self._feedback_var.set(f"背後・人体検知を {'ON' if enabled else 'OFF'} にしました。")

    def _on_toggle_pause(self) -> None:
        snap = self._worker.get_snapshot(include_frame=False)
        if snap.alert_state.paused:
            self._worker.resume()
            self._feedback_var.set("監視を再開しました。")
        else:
            self._worker.set_manual_pause(True)
            self._overlay.hide()
            self._feedback_var.set("監視を一時停止しました。")

    def _on_snooze_30s(self) -> None:
        self._worker.pause_for(30.0)
        self._overlay.hide()
        self._feedback_var.set("30秒間、監視を一時停止しました。")

    def _on_register_face(self) -> None:
        self._register_btn.configure(state="disabled")
        self._feedback_var.set("オーナー顔を解析・登録中...")

        def _worker_task() -> None:
            ok, msg = self._worker.register_current_frame_as_owner()
            if not self._is_closing:
                self._root.after(0, lambda: self._on_register_face_done(ok, msg))

        threading.Thread(target=_worker_task, name="RegisterOwnerFace", daemon=True).start()

    def _on_register_face_done(self, ok: bool, msg: str) -> None:
        if self._is_closing:
            return
        self._register_btn.configure(state="normal")
        self._feedback_var.set(msg)
        if not ok:
            messagebox.showwarning("オーナー登録", msg, parent=self._root)

    def _on_open_logs(self) -> None:
        log_dir = self._config.resolve_path(self._base_dir, self._config.intruder_save_dir)
        try:
            open_folder_in_explorer(log_dir)
        except Exception as exc:
            messagebox.showerror("エラー", f"フォルダを開けませんでした:\n{exc}", parent=self._root)

    def _sync_ui_from_worker_config(self) -> None:
        sim, confirm, hold = self._worker.get_validated_settings()
        self._sim_var.set(sim)
        self._sim_value_lbl.configure(text=f"{sim:.2f}")
        self._confirm_var.set(confirm)
        self._hold_var.set(hold)

    def _on_settings_changed(self, *_args) -> None:
        sim: float | None = None
        confirm: int | None = None
        hold: float | None = None

        try:
            sim = round(float(self._sim_var.get()), 2)
            self._sim_value_lbl.configure(text=f"{sim:.2f}")
        except (ValueError, tk.TclError):
            pass

        try:
            confirm = int(self._confirm_var.get())
        except (ValueError, tk.TclError):
            pass

        try:
            hold = float(self._hold_var.get())
        except (ValueError, tk.TclError):
            pass

        self._worker.update_config(
            similarity_threshold=sim,
            alert_confirm_frames=confirm,
            alert_hold_seconds=hold,
        )

    def _on_settings_commit(self, *_args) -> None:
        self._on_settings_changed()
        self._sync_ui_from_worker_config()

    def _on_save_config(self) -> None:
        self._on_settings_commit()
        try:
            self._worker.save_config(
                self._config_path,
                show_preview_on_start=bool(self._preview_enabled.get()),
            )
            self._feedback_var.set(f"設定を保存しました ({os.path.basename(self._config_path)})")
        except Exception as exc:
            messagebox.showerror("保存エラー", f"設定の保存に失敗しました:\n{exc}", parent=self._root)

    def _render_snapshot(self, snap: MonitorSnapshot) -> None:
        state = snap.alert_state

        if state.paused:
            if state.pause_remaining_seconds < float("inf"):
                self._status_banner.configure(
                    text=f"一時停止中（残り {int(state.pause_remaining_seconds) + 1} 秒）",
                    bg="#EF6C00",
                )
            else:
                self._status_banner.configure(text="一時停止中", bg="#EF6C00")
            self._pause_btn.configure(text="監視を再開")
            self._overlay.hide()
        elif not snap.camera_connected:
            self._status_banner.configure(text=snap.status_message, bg="#546E7A")
            self._pause_btn.configure(text="一時停止")
            self._overlay.hide()
        elif state.alert_active:
            self._status_banner.configure(text=f"警戒中: {state.reason}", bg="#C62828")
            self._pause_btn.configure(text="一時停止")
            self._overlay.show(state.reason)
        else:
            self._status_banner.configure(text="監視中（異常なし）", bg="#2E7D32")
            self._pause_btn.configure(text="一時停止")
            self._overlay.hide()

        sim_text = f"{snap.last_similarity:.2f}" if snap.last_similarity is not None else "-"
        person_text = f" | 人体: {len(snap.persons)}人" if self._person_det_enabled.get() else ""
        self._info_var.set(
            f"オーナー: {snap.owner_count}枚 | FPS: {snap.fps:.1f} | "
            f"類似度: {sim_text}{person_text} | ログ: {snap.saved_alert_count}件"
        )

        if self._preview_enabled.get() and snap.frame is not None:
            annotated = annotate_frame(
                snap.frame,
                [f.to_dict() for f in snap.faces],
                reason=state.reason_ascii,
                persons_info=[p.to_dict() for p in snap.persons],
            )
            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (self.PREVIEW_WIDTH, self.PREVIEW_HEIGHT), interpolation=cv2.INTER_AREA)
            pil_img = Image.fromarray(resized)
            self._preview_photo = ImageTk.PhotoImage(image=pil_img)
            self._preview_label.configure(image=self._preview_photo, text="")

    def _poll(self) -> None:
        if self._is_closing:
            return
        try:
            snap = self._worker.get_snapshot(include_frame=self._preview_enabled.get())
            self._render_snapshot(snap)
        except Exception as exc:
            logger.exception("UI更新中にエラーが発生しました: %s", exc)
        finally:
            if not self._is_closing:
                self._root.after(self.UI_POLL_MS, self._poll)

    def _on_close(self) -> None:
        if self._is_closing:
            return
        self._is_closing = True
        self._overlay.hide()
        self._worker.stop(timeout=3.0)
        self._overlay.destroy()
        try:
            self._root.destroy()
        except tk.TclError:
            pass

    def run(self) -> None:
        """監視ワーカーを開始し、UIイベントループを実行する。"""
        self._worker.start()
        if self._minimize_on_start:
            minimize_console()
            self._root.iconify()
        self._root.after(self.UI_POLL_MS, self._poll)
        self._root.mainloop()

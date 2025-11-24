import cv2
import numpy as np
import time
import winsound
import tomllib
from pathlib import Path


class ImageProcess:
    def __init__(self, device_id: int, template_path: str, width: int = 320, height: int = 240):
        self.cap = cv2.VideoCapture(device_id)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

        # テンプレート画像を初期化時に読み込み
        template = cv2.imread(template_path, cv2.IMREAD_UNCHANGED)
        if template is None:
            raise FileNotFoundError(f"テンプレート画像が見つかりません: {template_path}")
        if template.shape[2] != 4:
            raise ValueError("テンプレート画像にアルファチャンネルがありません")

        self.template_h, self.template_w = template.shape[:2]
        self.alpha = template[:, :, 3].astype(np.float32) / 255.0
        self.mask = self.alpha > 0
        self.template_norm = cv2.cvtColor(template[:, :, :3], cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        self.max_l2 = np.sqrt(np.sum(self.alpha ** 2))

    def read_frame(self):
        """フレームを読み込む"""
        return self.cap.read()

    def compare_image(self, frame, threshold: float = 0.9) -> tuple[bool, float]:
        """
        透過画像とフレームを比較し、類似度を判定する

        Args:
            frame: 比較するフレーム
            threshold: 一致と判定する閾値（デフォルト: 0.9）

        Returns:
            tuple[bool, float]: (閾値以上か, 類似度 0.0-1.0)
        """
        # フレームをクロップしてグレースケール化
        cropped_frame = frame[:self.template_h, :self.template_w]
        frame_gray = cv2.cvtColor(cropped_frame, cv2.COLOR_BGR2GRAY).astype(np.float32)

        # フレームをmin-max正規化（キャプチャの色範囲のズレを補正）
        frame_min = frame_gray[self.mask].min()
        frame_max = frame_gray[self.mask].max()
        if frame_max > frame_min:
            frame_norm = (frame_gray - frame_min) / (frame_max - frame_min)
        else:
            frame_norm = np.zeros_like(frame_gray)

        # L2ノルムで類似度を計算
        diff = (self.template_norm - frame_norm) * self.alpha
        l2_norm = np.sqrt(np.sum(diff ** 2))
        similarity = 1.0 - (l2_norm / self.max_l2) if self.max_l2 > 0 else 1.0

        return similarity >= threshold, similarity

    def release(self):
        """リソースを解放する"""
        self.cap.release()


def load_config(config_path: str = "config.toml") -> dict:
    """設定ファイルを読み込む"""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"設定ファイルが見つかりません: {config_path}")
    with open(path, "rb") as f:
        return tomllib.load(f)


def main():
    config = load_config()

    device_id = config["device"]["id"]
    device_width = config["device"]["width"]
    device_height = config["device"]["height"]
    img_path = config["template"]["path"]
    threshold = config["template"]["threshold"]
    countdown_seconds = config["timer"]["countdown_seconds"]
    beep_freq = config["beep"]["frequency"]
    beep_duration = config["beep"]["duration"]

    ip = ImageProcess(device_id, img_path, device_width, device_height)

    if not ip.cap.isOpened():
        print("ビデオデバイスを開けませんでした。")
        return

    frame_interval_ms = int(1000 / 60)

    # タイマー状態
    timer_active = False
    timer_end_time = 0.0
    last_beeped_second = -1

    try:
        while True:
            success, frame = ip.read_frame()
            if not success:
                print("フレームを読み込めませんでした。")
                break

            is_match, match_rate = ip.compare_image(frame, threshold)

            # マッチしたらタイマー開始
            if is_match and not timer_active:
                timer_active = True
                timer_end_time = time.time() + countdown_seconds
                last_beeped_second = int(countdown_seconds) + 1  # 最初のビープを有効にする

            # カウントダウン処理
            if timer_active:
                remaining = timer_end_time - time.time()
                current_second = int(remaining) if remaining > 0 else 0

                # 整数秒が変わったらビープ
                if current_second != last_beeped_second and current_second >= 0:
                    winsound.Beep(beep_freq, beep_duration)
                    last_beeped_second = current_second

                if remaining <= 0:
                    timer_active = False

                # カウントダウン表示
                cv2.putText(frame, f"{remaining:.1f}s", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            color = (255, 0, 0) if is_match else (0, 0, 255)
            text = f"Match: {match_rate:.1%}"
            cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            cv2.imshow("Preview", frame)

            if cv2.waitKey(frame_interval_ms) & 0xFF == ord('q'):
                break
    finally:
        ip.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

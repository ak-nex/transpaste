import json5
import threading
import queue
import time
import sys
import torch

import numpy as np
import sounddevice as sd
import keyboard
import pyperclip
from pynput.keyboard import Controller, Key
from transformers import AutoModel

# --- Загрузка настроек ---
try:
    with open("settings.json", "r", encoding="utf-8") as f:
        config = json5.load(f)
except FileNotFoundError:
    print("Файл settings.json не найден!")
    config = {}

validate_config = lambda: [
    key for key in ["hotkey", "model_revision", "future_context_ms", "device", "noise_threshold"]
    if key not in config
]

missing = validate_config()
if missing:
    raise ValueError(f"В settings.json отсутствуют настройки: {', '.join(missing)}")

# --- Глобальные переменные ---
audio_queue = queue.Queue()
is_recording = False
audio_stream = None
model = None
keyboard_controller = Controller()

def load_model():
    """Загружает модель GigaAM-v4."""
    global model
    print("Загрузка модели GigaAM-v4 (это может занять время)...")
    model = AutoModel.from_pretrained(
        "ai-sage/GigaAM-v4",
        revision=config["model_revision"],
        trust_remote_code=True,
        device=config["device"],
        fp16_encoder=True,
    ).eval()
    print("Модель загружена.")

def audio_callback(indata, frames, time_info, status):
    """Callback для sounddevice: складывает аудио в очередь."""
    if status:
        print(f"Ошибка аудио: {status}", file=sys.stderr)
    if is_recording:
        # Конвертируем в моно и float32, если нужно
        mono = indata.mean(axis=1) if indata.ndim > 1 else indata
        
        audio_chunk = mono.copy()
        # Вычисляем среднеквадратичную громкость (RMS) полученного куска
        # Для тишины значение будет близко к 0.0, для шума — чуть выше, для голоса — заметно выше.
        rms = np.sqrt(np.mean(audio_chunk**2))
        if (rms > config["noise_threshold"]):
            audio_queue.put(audio_chunk)

def transcribe_loop():
    """Цикл транскрибации в отдельном потоке."""
    global is_recording
    print("Ожидание речи...")
    
    # Создаем потоковый объект модели
    # Важно: create_stream должен вызываться для каждого сеанса записи
    # В документации v4 это делается один раз, но мы пересоздаем для чистоты
    stream = model.create_stream(future_context_ms=config["future_context_ms"])
    
    full_text = ""
    no_sound_sleep_seconds = 1
    wait_new_chunk_seconds = 0.2
    silence_flushed = False
    
    while is_recording:
        audio_chunks = get_all(audio_queue)
        if not audio_chunks:
            # print("No chunks") # Для отладки
            if not silence_flushed:
                silence_samples = int(16000 * (config["future_context_ms"] / 1000))
                silence = np.zeros(silence_samples, dtype=np.float32)
                full_text = transcribe_and_paste([silence], stream, full_text)
                silence_flushed = True
            time.sleep(no_sound_sleep_seconds)
            continue

        full_text = transcribe_and_paste(audio_chunks, stream, full_text)
        silence_flushed = False
        time.sleep(wait_new_chunk_seconds)

    # После остановки записи, забираем остаток
    final_result = stream.flush()
    final_text = full_text + final_result["e2e"].text
    
    if final_text:
        print(f"\n[Финальный текст]: {final_text}")
    else:
        print("Речь не распознана.")

def transcribe_and_paste(audio_chunks: list[np.ndarray], stream, full_text: str) -> str:
    """
    Конкатенирует аудио-чанки, преобразует в тензор и отправляет в модель.
    Вставляет текст в активное окно.
    Возвращает обновленный full_text.
    """
    audio = np.concatenate(audio_chunks).astype(np.float32)

    # Модель ожидает тензоры, конвертируем numpy в torch
    packet = torch.from_numpy(audio).float()
    
    # Отправляем в поток и получаем частичный текст
    partial_result = stream.transcribe_partial(packet)
    new_text = partial_result["e2e"].text
    paste_text(new_text)
    
    # Проверяем, изменился ли текст (чтобы не дублировать)
    if new_text and new_text != full_text:
        full_text += new_text
        # print(f"[Частично]: {full_text}") # Раскомментириовать для отладки
        
    return full_text


def paste_text(text):
    """Вставляет текст в активное окно через буфер обмена."""
    if not text:
        return
    # Сохраняем старый буфер обмена (опционально)
    try:
        old_clipboard = pyperclip.paste()
    except:
        old_clipboard = None
    
    pyperclip.copy(text)
    time.sleep(0.05)  # Даем приложению время увидеть буфер
    
    # Эмулируем Ctrl+V
    with keyboard_controller.pressed(Key.ctrl):
        keyboard_controller.press('v')
        keyboard_controller.release('v')
    
    # Восстанавливаем буфер (опционально, можно убрать)
    time.sleep(0.1)
    if old_clipboard is not None:
        pyperclip.copy(old_clipboard)

def toggle_recording():
    """Переключает состояние записи."""
    global is_recording, audio_stream
    
    if not is_recording:
        # Старт
        is_recording = True
        print("\n>>> Запись началась. Нажмите хоткей еще раз для остановки.")
        
        # Запускаем поток транскрибации
        trans_thread = threading.Thread(target=transcribe_loop, daemon=True)
        trans_thread.start()
        
        # Запускаем аудиопоток
        audio_stream = sd.InputStream(
            callback=audio_callback,
            channels=1,
            samplerate=16000,
            dtype='float32',
            blocksize=1600  # ~100 мс при 16кГц
        )
        audio_stream.start()
    else:
        # Стоп
        is_recording = False
        if audio_stream:
            audio_stream.stop()
            audio_stream.close()
            audio_stream = None
        print("\n<<< Запись остановлена. Ожидание финального текста...")

def get_all(q: queue.Queue) -> list[np.ndarray]:
    items = []
    
    while True:
        try:
            # Извлекаем элемент без ожидания. 
            # Если очередь пуста, сразу сработает исключение queue.Empty
            item = q.get_nowait()
            items.append(item)
            
            # РЕКОМЕНДАЦИЯ: Раскомментируйте строку ниже, если 
            # в вашем коде используется метод q.join()
            # q.task_done() 
            
        except queue.Empty:
            # Как только элементы закончились, выходим из цикла
            break
            
    return items

def main():
    load_model()
    
    hotkey = config["hotkey"]
    print(f"Программа готова. Нажмите {hotkey.upper()} для старта/остановки записи.")
    print("Нажмите Ctrl+C для выхода.")
    
    # Регистрируем глобальный хоткей
    keyboard.add_hotkey(hotkey, toggle_recording)
    
    try:
        # Бесконечное ожидание — программа работает, пока не нажмут Ctrl+C
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("Выход.")

if __name__ == "__main__":
    main()
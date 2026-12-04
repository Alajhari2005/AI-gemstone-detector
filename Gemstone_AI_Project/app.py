import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import json
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
import customtkinter as ctk
from tkinter import filedialog, messagebox
import arabic_reshaper
from bidi.algorithm import get_display

def ar(text):
    """إعادة تشكيل وضبط اتجاه النص العربي للعرض الصحيح في Tkinter"""
    reshaped = arabic_reshaper.reshape(text)
    return get_display(reshaped)

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

GEM_INFO = {
    "Diamond": ("الألماس (Diamond)", "أصلب المعادن الطبيعية على الإطلاق (10 على مقياس موهس)، يتكون من الكربون النقي ويتميز بانكساره الضوئي الفائق."),
    "Ruby": ("الياقوت الأحمر (Ruby)", "حجر كريم نادر من عائلة الكوروند، يتميز بلونه الأحمر القاني وصلابته العالية."),
    "Emerald": ("الزمرد (Emerald)", "أشهر أحجار البريل، يتميز بلونه الأخضر الزمردي العميق."),
    "Sapphire Blue": ("الزفير الأزرق (Sapphire)", "حجر كريم من عائلة الكوروند، يتميز بلونه الأزرق الملكي وبريقه العالي."),
    "Amethyst": ("الجمشت (Amethyst)", "نوع بنفسجي من الكوارتز، يُعرف بتدرجاته اللونية الجذابة."),
    "Turquoise": ("الفيروز (Turquoise)", "حجر معتم بلون أزرق مخضر، يُستخدم في الحلي منذ آلاف السنين."),
    "Lapis Lazuli": ("اللازورد (Lapis Lazuli)", "صخر كريم بلون أزرق ملكي عميق غالباً ما يتخلله بريق البيريت الذهبي."),
    "Malachite": ("الملاكيت (Malachite)", "حجر أخضر يتميز بخطوطه وحلقاته المتموجة الفريدة."),
    "Peridot": ("الزبرجد (Peridot)", "حجر كريم بلون أخضر زيتوني مشرق، يتكون في أعماق وشاح الأرض."),
    "Citrine": ("السترين (Citrine)", "نوع شفاف من الكوارتز يتراوح لونه بين الأصفر الذهبي والبرتقالي."),
    "Limestone": ("الحجر الجيري (Limestone)", "صخر رسوبي يتكون أساساً من كربونات الكالسيوم (الكالسيت)، شائع الاستخدام في البناء والصناعة."),
    "Granite": ("الجرانيت (Granite)", "صخر ناري جوفي خشن الحبيبات يتكون أساساً من الكوارتز والفلسبار والميكا."),
    "Basalt": ("البازلت (Basalt)", "صخر ناري بركاني داكن اللون وكثيف، يتكون من التبريد السريع للحمم البركانية."),
    "Sandstone": ("الحجر الرملي (Sandstone)", "صخر رسوبي يتكون من حبيبات معدنية بحجم الرمل متماسكة معاً."),
    "Marble": ("الرخام (Marble)", "صخر متحول ينتج عن تعرض الحجر الجيري لحرارة وضغط شديدين في باطن الأرض."),
    "Quartzite": ("الكوارتزيت (Quartzite)", "صخر متحول صلب جداً ينتج عن تحول الحجر الرملي الغني بالكوارتز."),
    "Coal": ("الفحم الحجري (Coal)", "صخر رسوبي عضوي أسود قابل للاشتعال يتكون من بقايا نباتية متحجرة.")
}

class GemstoneClassifierApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("نظام الذكاء الاصطناعي للتعرف على الأحجار الكريمة والصخور")
        self.geometry("760x640")
        self.resizable(False, False)

        try:
            self.model = tf.keras.models.load_model("gemstone_model_best.keras")
            with open("labels.json", "r", encoding="utf-8") as f:
                self.labels = json.load(f)
        except Exception as e:
            messagebox.showerror("خطأ في التحميل", f"تأكد من وجود ملف النموذج و labels.json:\n{e}")
            self.destroy()
            return

        self.selected_image_path = None
        self.setup_ui()

    def setup_ui(self):
        title_label = ctk.CTkLabel(
            self, text=ar("💎 نظام تصنيف الأحجار الكريمة والصخور بالذكاء الاصطناعي"),
            font=ctk.CTkFont(size=21, weight="bold")
        )
        title_label.pack(pady=(20, 5))

        subtitle_label = ctk.CTkLabel(
            self, text=ar("مدعوم بشبكة EfficientNetB3 العميقة وتقنية التحقق متعدد الزوايا (TTA) - 17 فئة"),
            font=ctk.CTkFont(size=13), text_color="#A0A0A0"
        )
        subtitle_label.pack(pady=(0, 15))

        self.image_frame = ctk.CTkFrame(self, width=300, height=300, corner_radius=15)
        self.image_frame.pack(pady=10)
        self.image_frame.pack_propagate(False)

        self.image_label = ctk.CTkLabel(
            self.image_frame, text=ar("لم يتم اختيار صورة بعد\nاضغط على الزر أدناه لاختيار صورة حجر أو صخرة"),
            font=ctk.CTkFont(size=14), text_color="#888888"
        )
        self.image_label.pack(expand=True)

        btn_frame = ctk.CTkFrame(self, fg_color="transparent")
        btn_frame.pack(pady=15)

        self.select_btn = ctk.CTkButton(
            btn_frame, text=ar("📁 اختيار صورة الحجر"), command=self.select_image,
            width=180, height=40, font=ctk.CTkFont(size=15, weight="bold")
        )
        self.select_btn.grid(row=0, column=0, padx=10)

        self.predict_btn = ctk.CTkButton(
            btn_frame, text=ar("🔍 تحليل والتعرف على الحجر"), command=self.predict_gemstone,
            width=210, height=40, font=ctk.CTkFont(size=15, weight="bold"),
            fg_color="#2E8B57", hover_color="#226B42", state="disabled"
        )
        self.predict_btn.grid(row=0, column=1, padx=10)

        self.result_frame = ctk.CTkFrame(self, width=660, height=135, corner_radius=12)
        self.result_frame.pack(pady=10)
        self.result_frame.pack_propagate(False)

        self.result_title = ctk.CTkLabel(
            self.result_frame, text=ar("النتيجة: بانتظار تحليل الصورة..."),
            font=ctk.CTkFont(size=18, weight="bold"), text_color="#4DA6FF"
        )
        self.result_title.pack(pady=(12, 2))

        self.confidence_label = ctk.CTkLabel(
            self.result_frame, text=ar("درجة الثقة الاحتمالية (Confidence Score): ---"),
            font=ctk.CTkFont(size=15, weight="bold"), text_color="#00E676"
        )
        self.confidence_label.pack(pady=2)

        self.desc_label = ctk.CTkLabel(
            self.result_frame, text="", font=ctk.CTkFont(size=13),
            text_color="#CCCCCC", wraplength=620
        )
        self.desc_label.pack(pady=(4, 10))

    def select_image(self):
        file_path = filedialog.askopenfilename(
            title="اختر صورة الحجر أو الصخرة",
            filetypes=[("ملفات الصور", "*.jpg *.jpeg *.png *.webp *.bmp")]
        )
        if file_path:
            self.selected_image_path = file_path
            img = Image.open(file_path).convert("RGB")
            ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=(270, 270))
            self.image_label.configure(image=ctk_img, text="")
            self.predict_btn.configure(state="normal")
            self.result_title.configure(text=ar("الصورة جاهزة، اضغط على زر التحليل"), text_color="#4DA6FF")
            self.confidence_label.configure(text=ar("درجة الثقة الاحتمالية (Confidence Score): ---"), text_color="#00E676")
            self.desc_label.configure(text="")

    def predict_gemstone(self):
        if not self.selected_image_path:
            return

        img = Image.open(self.selected_image_path).convert("RGB")
        img_resized = img.resize((300, 300))

        # تمرير الصورة الأصلية والمعكوسة أفقياً للحفاظ على أعلى دقة
        img_orig = np.array(img_resized, dtype=np.float32)
        img_flip_h = np.array(ImageOps.mirror(img_resized), dtype=np.float32)

        batch = np.stack([img_orig, img_flip_h], axis=0)
        preds = self.model.predict(batch, verbose=0)
        avg_pred = np.mean(preds, axis=0)

        top_idx = int(np.argmax(avg_pred))
        confidence = float(avg_pred[top_idx]) * 100
        gem_key = self.labels[top_idx]

        if confidence < 65.0:
            self.result_title.configure(
                text=ar("⚠️ غير معروف: الصورة خارج نطاق التصنيف أو غير واضحة"),
                text_color="#FF5252"
            )
            self.confidence_label.configure(
                text=ar(f"أقرب تشابه محتمل ({gem_key}): {confidence:.2f}% (أقل من حد الثقة 65%)"),
                text_color="#FFB74D"
            )
            self.desc_label.configure(
                text=ar("النظام مدرب على 13 فئة من الأحجار الكريمة والصخور. يرجى إدخال صورة واضحة.")
            )
        else:
            arabic_name, description = GEM_INFO.get(gem_key, (gem_key, ""))
            self.result_title.configure(text=ar(f"النوع المتوقع: {arabic_name}"), text_color="#4DA6FF")
            self.confidence_label.configure(
                text=ar(f"درجة الثقة الاحتمالية (Confidence Score): {confidence:.2f}%"),
                text_color="#00E676"
            )
            self.desc_label.configure(text=ar(description))

if __name__ == "__main__":
    app = GemstoneClassifierApp()
    app.mainloop()
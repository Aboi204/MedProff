# MedProff Studio

**أداة مجانية بالكامل (`$0`) لتحويل أي محاضرة طبية (`PDF`) إلى شرح صوتي عميق ومنهجي لكافة مواد الطب.**

يعتمد المشروع على هندسة تربوية متعددة المحاور مستخلصة من المنهج الاستنباطي للأستاذ الدكتور **عبد المتعال فودة** (بلا لزمات شخصية وبلا تمثيل شفوي)، مدعومةً بقراءة المخططات البصرية عبر `Gemini Vision`، وذاكرة تراكمية بين المقاطع (`Rolling Concept Ledger`)، ومحرك صوت عصبي حديث (`Gemini Native TTS` + `ffmpeg loudnorm`).

---

## المعمارية السريعة (Architecture Overview)

```text
Uploaded Medical PDF
   ├── src/studio/pdf_parser.py      (Text + rawdict overlap fix + Gemini Vision for diagrams)
   ├── data/pedagogy/                (v2.0 General Medical Constitution + 7 Archetypes / 28 Subpatterns)
   ├── src/studio/lecture_engine.py  (Macro Planner + Subpattern Routing + Rolling Concept Ledger + Guardrails)
   ├── src/studio/tts_engine.py      (Gemini Native TTS 3.8/3.1/2.5 + Medical Symbol Normalization + ffmpeg loudnorm)
   └── app/studio.py                 (Local Streamlit Studio UI on http://localhost:8501)
```

---

## التشغيل السريع (Quickstart)

### 1. المتطلبات (Prerequisites)
- Python `3.11+`
- `ffmpeg` و `ffprobe` متاحان على `PATH`
- مفتاح مجاني من [Google AI Studio](https://aistudio.google.com/apikey) (`GEMINI_API_KEY`) — يمكنك وضع أكثر من مفتاح مفصولين بفاصلة للتدوير التلقائي عند حد الحصة المجانية.

### 2. التثبيت والإعداد
```powershell
pip install -r requirements.txt
Copy-Item .env.example .env
# افتح ملف .env وضع مفتاح GEMINI_API_KEY الخاص بك
```

### 3. تشغيل الاستوديو
```powershell
python -m streamlit run app/studio.py --server.port 8501
```
أو مباشرة على Windows عبر تشغيل [run_studio.bat](run_studio.bat)، ثم افتح `http://localhost:8501`.

### 4. تشغيل الاختبارات
```powershell
pytest tests/ -v
```
> **ملاحظة:** اختبار `test_pdf_parser_chapter_02` يتحقق من ملف PDF الفصل الثاني إذا كان محملاً محلياً (`data/pilot_ch02/book/`). ملفات الـ PDF والصوتيات الثقيلة مستبعدة من Git عمداً، ويمكن إعادة تحميلها عبر سكربتات `src/prep/`.

---

## هيكل المشروع (Repository Structure)

| المسار | الوصف |
| :--- | :--- |
| `app/studio.py` | واجهة الاستوديو التفاعلية (Streamlit) |
| `src/studio/` | المحرك الأساسي: `pdf_parser.py`، `lecture_engine.py`، `tts_engine.py` |
| `data/pedagogy/` | العقل التربوي `v2.0`: `general_medical_constitution.md` و `archetype_exemplars.json` (7 أنماط / 28 قالباً فرعياً) |
| `src/prep/` | سكربتات تجهيز البيانات والمزامنة مع Google Drive وتوليد دفاتر Google Colab |
| `src/factory/` | أدوات التقطيع والمطابقة والتحقق من العزل الحرفي وعزل العينة المحجوبة (`holdout`) |
| `workflows/` | خطوط عمل Antigravity متعددة الوكلاء (`build_pilot_dataset.py`, `build_phase2_archetype_bank.py`, `evaluate_holdout_mastery.py`) |
| `notebooks/` | دفاتر Google Colab GPU لتفريغ `faster-whisper large-v3-turbo` |
| `tests/` | اختبارات الوحدة والتكامل (`test_studio.py`, `test_pilot_pipeline.py`) |
| `HANDOFF.md` | **اقرأه أولاً إذا كنت ستكمل العمل على المشروع:** آخر ما وصلنا إليه والخطوات التالية بالترتيب |
| `TODO.md` | المهام المؤجلة الخاصة بمنهجية أ.د. عبد المتعال فودة |
| `GEMINI.md` | القواعد الصارمة الحاكمة لأي وكيل أو مطور يعمل على المستودع |

---

## للمطور التالي (Continuing Development)
ابدأ بقراءة **[HANDOFF.md](HANDOFF.md)** ثم **[GEMINI.md](GEMINI.md)** و **[TODO.md](TODO.md)** لمعرفة آخر حالة مستقرة وخطة التطوير القادمة.

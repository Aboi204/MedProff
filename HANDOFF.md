# MedProff — دليل التسليم والاستكمال (Project Handoff)

> **آخر تحديث:** 2026-12-02  
> **الحالة الحالية:** **المرحلة 1 والمرحلة 2 مكتملتان بالكامل ومختبرتان** — الاستوديو يعمل محلياً بنسخة العقل التربوي `v2.0` (`16/16` اختبار ناجح عند توفر ملف PDF الفصل الثاني).

هذا الملف مكتوب خصيصاً لأي مطور أو وكيل ذكاء اصطناعي سيكمل العمل وراء المالك، بحيث يعرف في 3 دقائق: **ماذا أنجزنا، لماذا اتخذنا قراراتنا الهندسية، ما الذي لم يُرفع على Git، وما هي الخطوة التالية مباشرة.**

---

## 1. آخر خطوة تم إنجازها (Current Stable State)

1. **التجربة الاسترشادية والاختبار الأعمى (`data/pilot_ch02/`):**
   - تم تفريغ 6 محاضرات من شابتر 2 (`Autonomic`) عبر Colab `faster-whisper large-v3-turbo` مع عزل محاضرة الاختبار `H8rE8wl2Ybw` (`Alpha Blockers`) في `data/holdout/`.
   - نتيجة الاختبار الأعمى الثلاثي (`data/pilot_ch02/eval/holdout_report.md`):
     - `Gemini + Playbook + Exemplars`: **`4.4 / 5`**
     - `Generic Baseline`: **`2.8 / 5`**
     - `Qwen2.5-7B QLoRA (SFT + DPO)`: **`1.2 / 5`** (انهيار تكراري وهلاوس).
   - **قرار معماري ثابت:** الاعتماد على **هندسة الدستور + بنك الأنماط الموجه سياقياً فوق نماذج Gemini الكاملة**، وتجميد تدريب أوزان `QLoRA/DPO` تماماً.

2. **المرحلة 1 (ترقية المحرك الأساسي وإصلاح العلل):**
   - تعميم الأسلوب لكافة مواد الطب مع **حظر كامل** للزمات الشخصية (`يا بطل`, `بيلطش`, إلخ) ولتمثيل الامتحان الشفوي (`الممتحن / في الشفوي`).
   - ترقية `src/studio/pdf_parser.py`: دعم `rawdict` لتداخل الأعمدة + رصد الصفحات ذات المخططات البصرية (تجاهل شعارات السلايدات المتكررة) وتحليلها عبر `Gemini Vision`.
   - ترقية `src/studio/lecture_engine.py`: تغطية حتى `120,000` حرف من الـ PDF، سحب النص الكامل لكل مقطع من صفحاته الفعلية، ذاكرة تراكمية بين المقاطع (`Rolling Concept Ledger`) لمنع التكرار ونسخ ختام المقطع السابق، حارس اكتمال ومنع اللزمات، وأولوية لنماذج Flash الكاملة (`gemini-3-flash-preview` ← `gemini-flash-latest` ← `gemini-3.5-flash`).
   - ترقية `src/studio/tts_engine.py`: عزل قاطع لوسوم `<pedagogical_thinking>` و `<segment_ledger>`، تطبيع الوحدات والرموز لكل مواد الطب، تقطيع آمن عند `1800` حرف (مع تقسيم تلقائي عند `950` عند الحاجة)، تدوير مفاتيح API ونماذج `Gemini Native TTS` (`3.8 / 3.1 / 2.5`)، توحيد شدة الصوت عبر `ffmpeg loudnorm (-16 LUFS)`، وإزالة جملة التعليمات من `contents` حتى لا يقرأها `gemini-3.8-flash-tts` بصوت عالٍ.

3. **المرحلة 2 (الاستقراء متعدد الشباتر — العقل التربوي `v2.0`):**
   - تم اختيار وتفريغ **11 محاضرة متنوعة (~8.9 ساعة)** عبر **7 شباتر طبية** (`ch01_general`, `ch04_autacoids`, `ch05_cardio`, `ch07_respiratory`, `ch09_endocrine`, `ch10_cns`, `ch11_antimicrobial`) عبر `notebooks/03_Colab_Phase2_MultiChapter_ASR.ipynb`.
   - استخراج **43 نافذة تدريسية عالية الكثافة** (`data/phase2_multichapter/restored_windows.json`، أدنى نسبة حفظ حرفي `0.9359`، صفر تراجع) وتحليلها على **5 محاور** عبر `workflows/build_phase2_archetype_bank.py`.
   - توليد:
     - `data/pedagogy/general_medical_constitution.md` (**الإصدار `v2.0`**)
     - `data/pedagogy/archetype_exemplars.json` (**الإصدار `v2.0` — 7 أنماط معرفية / 28 قالباً فرعياً موثقاً بدليل إيقاع `pacing_guide`**)
     - `data/phase2_multichapter/phase2_synthesis_report.md`
   - دمج التوجيه السياقي للقوالب الفرعية (`_score_subpattern` + `select_archetype_exemplars`) داخل `src/studio/lecture_engine.py`.

---

## 2. الخطوة التالية مباشرة (What To Build Next)

### الأولوية الأولى (التوجه المعماري المقترح): «عقل من طبقتين + قاعدة بيانات التخصصات» (`2-Layer Specialty Brain`)
بعد اختبار الاستوديو على محاضرة `Cardiology`، تبيّن أن تعميم عدسة واحدة على كل تخصصات الطب لا يكفي لإبراز عقلية كل تخصص (مثل قراءة الـ `ECG` وخوارزميات الطوارئ في الباطنة/الكارديو، أو الطبقات التشريحية الثلاثية الأبعاد في الجراحة، أو ربط `Gross/Microscopy` في الباثولوجي).

**الخطة التنفيذية المقترحة للخطوة القادمة:**
1. **إعادة هيكلة `data/pedagogy/` إلى طبقتين:**
   - `data/pedagogy/core_algorithm.md`: الخوارزمية الأم الموحدة للشرح الطبي (مبنية بالفعل في `general_medical_constitution.md v2.0`).
   - `data/pedagogy/specialties/<specialty_key>/`: مجلد لكل تخصص يحتوي على `specialty_overlay.md` + `specialty_exemplars.json`:
     - `pharmacology_physiology/` (جاهز من شباتر د. فودة الحالية).
     - `cardiology_internal_medicine/` (**أول تخصص يُبنى كاختبار إثبات قيمة `Proof of Jump`**).
     - ثم التوسع تدريجياً: `surgery_anatomy/`, `pathology/`, `microbiology/`.
2. **إضافة اختيار المادة في `app/studio.py`:** قائمة منسدلة واضحة يختار فيها الطالب تخصص المحاضرة عند رفع الـ PDF لتمرير `specialty_key` إلى `plan_lecture` و `generate_segment`.
3. **بناء أول تخصص جديد (`Cardiology / Internal Medicine`):** اختيار **2–3 محاضرات فقط** لأفضل دكتور كارديو/باطنة (يحدده مالك المشروع)، وتشغيل نفس خط أنابيب Phase 2 (`Whisper` على Colab + `5-Axis` على Antigravity)، ثم اختبار نفس محاضرة الكارديو ومقارنة الجودة «قبل وبعد».

### الأولوية الثانية (المهام المؤجلة في `TODO.md`):
- استكمال استخلاص ما تبقى من شباتر الفارماكولوجي لأ.د. عبد المتعال فودة.
- إجراء دراسة تحليلية عميقة لعقلية د. فودة التدريسية وكشف «سر عبقريته» بعد استكمال تغطية الفارما.

### ميزات واجهة مؤجلة لمرحلة لاحقة (`Make It Work First`):
- فهرس فصول متزامن مع أرقام الصفحات والأوقات (`Slide-Synced Chapters & Timestamps`).
- مخطط سبورة بصرية (`Visual Causal Diagram / Mermaid`) مرافق لكل مقطع.
- ميزة «اسأل الأستاذ في اللي سمعته» (`Pause & Ask Q&A`) داخل صفحة المحاضرة.

---

## 3. أصول خارجية غير مرفوعة على Git (للحفاظ على خفة وأمان المستودع)

المستودع يستبعد عمداً الملفات السرية والملفات الثنائية الضخمة (انظر `.gitignore`):
- **مفاتيح API:** ملف `.env` غير مرفوع؛ انسخ `.env.example` إلى `.env` وأضف `GEMINI_API_KEY`.
- **ملفات الصوت (`.opus`, `.mp3`, `.wav`) وملفات المحاضرات المولّدة (`data/lectures/`):**
  - لإعادة تحميل صوتيات الفصل الثاني: `python src/prep/pilot_ans_setup.py audio`
  - لإعادة تحميل صوتيات المرحلة الثانية (11 محاضرة): `python src/prep/phase2_multichapter_setup.py audio`
- **ملفات الكتاب (`data/**/book/*.pdf`):**
  - محفوظة في Google Drive (`Mansoura Clinical Pharmacology Vol 1`, Folder ID: `1mBLwPpCrOmLTW8BPgM58RUFM-WCbFCCx`).
  - ملفات النصوص المقطّعة (`book_sections.json` و `data/phase2_multichapter/book_sections/*.json`) **مرفوعة بالفعل في المستودع** فلا تحتاج لإعادة تحميل الـ PDFs إلا إذا أردت إعادة التقطيع أو تشغيل `test_pdf_parser_chapter_02`.
- **دفاتر Google Colab:**
  - محفوظة في `notebooks/` (خصوصاً `03_Colab_Phase2_MultiChapter_ASR.ipynb`) ومزامنة Drive في `src/prep/phase2_drive_sync.py`.

---

## 4. قواعد غير قابلة للكسر قبل أي تعديل (`GEMINI.md`)
1. **قدسية النص المنطوق (`>= 0.90`):** ممنوع إعادة صياغة أو «تفصيح» كلام أي أستاذ داخل تفريغات التدريب الأصلية؛ الترميم يقتصر على تصحيح المصطلحات الإنجليزية وإزالة ضوضاء ASR.
2. **عزل العينة المحجوبة (`data/holdout/`):** ممنوع تماماً قراءة أو إدخال `H8rE8wl2Ybw` في أي خط أنابيب تدريب أو استخلاص.
3. **سياسة التكلفة الصفرية (`$0`):** عدم إدخال أي API أو خدمة استضافة أو محرك صوت مدفوع.
4. **نقاء الأسلوب:** صفر لزمات شخصية مبتذلة، وصفر تمثيل لامتحانات الشفوي.

# FURHUD AI 0.2.0

**Reproducible CPU run.** Use `sh scripts/check_install.sh` from the source root in a fresh native Python 3.12 environment. The H reader on Linux ARM64 keeps four interleaved accumulators for its 64-channel LayerNorm on the affected CPU path, using the single locked PyTorch 2.16 wheel and native backward. On macOS 15 arm64 use `python -I -m furhud_ai.cpu MODULE ...` for the whole run, including independent reference calculations. The launcher orders dense float32 matrix products by inner index with double intermediates and a float32 accumulator. It is slower. In Python, wrap the whole calculation in `with execution():` after `from furhud_ai.cpu import execution`. Importing the package alone does not activate this mode. Running the test suite directly without the launcher on macOS 15 can still fail the historical structure T comparison. Other supported hosts use ordinary matrix products. No reference, threshold or CPU thread setting is changed.

**تشغيل CPU القابل للتكرار.** شغّل `sh scripts/check_install.sh` من جذر المصدر في بيئة Python 3.12 أصلية جديدة. على Linux ARM64 يستخدم H أربعة مجمّعات متداخلة لتطبيع قنواته الـ64 في المسار المتأثر، مع عجلة PyTorch 2.16 المقفلة وحدها والتدرج الأصلي. على macOS 15 ARM64 استخدم `python -I -m furhud_ai.cpu MODULE ...` للتشغيل كله بما فيه الحساب التاريخي المستقل. يرتّب المشغّل ضرب المصفوفات الكثيفة float32 بحسب فهرس الجمع ويستخدم حسابًا وسيطًا مزدوج الدقة مع مُجمّع float32. هذا المسار أبطأ. في Python استورد `from furhud_ai.cpu import execution` وضع العملية كاملةً داخل `with execution():`. لا يتفعّل هذا الوضع بمجرد الاستيراد. قد يخفق اختبار T التاريخي لفرع structure على macOS 15 عند تشغيله مباشرةً خارج المشغّل. تستخدم بقية المنصات المدعومة الضرب المعتاد. لم تتغيّر المراجع أو الحدود أو إعدادات الخيوط.


[التثبيت · Install](QUICKSTART.md) · [سجل التغييرات · Changes](CHANGELOG.md)

## تجربة محلية على المعالج المركزي

بعد التثبيت شغّل العرض مرة واحدة بالعربية أو الإنجليزية، أو احفظ النتائج بصيغة JSON. تحتاج هذه الأوامر إلى النسخة 0.2.0. تبقى أمثلة السفينة والمعدّلات والقارئَين متاحة منذ 0.1.0.

```sh
printf '%s\n' XY AC 0 q | python -I -m furhud_ai.experience_order --interactive
python -I -m furhud_ai.experience_order --seed 211 --language en
python -I -m furhud_ai.experience_order --seed 211 --json
```

يتعلّم متحكم GRU القانون الثاني من إشارات مولّدة. بعد تثبيته، يتعلّم فاحص خطي على حزم أخرى قراءة القانون الأول من حالة واحدة. يتيح [دليل القياس](docs/ar/experience-order.md) فحص تكرار القانون وتبديله ونقل الفاحص بين ثلاثة مواعيد. تغيّر الدرجة لا يقتضي تغيّر الاختيار. يقتصر `--intervene` على قراءة الأثر الفوري لإزاحة الحالة. لا يختبر التمرين فهم العربية ولا يغيّر AS.

اجتازت الوحدات الأساسية الاختبارات الـ64 في فحوص مستضافة سابقة على Ubuntu 24.04 بمعماريتَي ARM64 وx86_64 وعلى macOS 15 بمعمارية ARM64. احتاج macOS 15 إلى المشغّل، ونجح التشغيل المباشر في 63 من 64. لم نثبت زوال عطل SME على جهاز Linux مستقل متأثر. [تفاصيل الفحوص](tests/README.ar.md)

تتطلب الحزمة Python 3.12. تضم العجلة الشيفرة وبيانات الحزمة والإشعارات. ترافق المصدر أمثلة النص وملفات الاختبار. يخص [معرّف البرنامج السابق](https://doi.org/10.5281/zenodo.25417446) الإصدار 0.1.0 وحده. استشهد برقم النسخة ومعرّف الالتزام.

## Local CPU exercise

After installation use the commands above for an Arabic interaction, English output or a JSON report. These commands require version 0.2.0. Both readers and the ship and rate examples remain available from v0.1.0.

A GRU controller learns the second rule from generated signals. Once it is frozen, a linear probe learns on separate packets to read the first rule from one state. The [measurement guide](docs/en/experience-order.md) covers repeats, swaps and probe transfer across three times. Scores can move without changing a choice. The `--intervene` option measures only the immediate effect of a state edit. The exercise leaves AS unchanged and cannot test Arabic comprehension.

The core modules passed all 64 tests in earlier hosted checks on Ubuntu 24.04 (ARM64 and x86_64) and macOS 15 (ARM64). On macOS 15 the launcher was required. Direct execution passed 63 of 64. No independent affected Linux host demonstrated the SME fix. [Test details](tests/README.md)

The package requires Python 3.12. The wheel contains the modules, package metadata and notices. The source supplies text examples and tests. The [previous software DOI](https://doi.org/10.5281/zenodo.25417446) identifies v0.1.0 only. Cite the version and commit.

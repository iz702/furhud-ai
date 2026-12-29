# FURHUD AI 0.2.0 · البدء السريع · Quick start

**Reproducible CPU run.** Use `sh scripts/check_install.sh` from the source root in a fresh native Python 3.12 environment. The H reader on Linux ARM64 keeps four interleaved accumulators for its 64-channel LayerNorm on the affected CPU path, using the single locked PyTorch 2.16 wheel and native backward. On macOS 15 arm64 use `python -I -m furhud_ai.cpu MODULE ...` for the whole run, including independent reference calculations. The launcher orders dense float32 matrix products by inner index with double intermediates and a float32 accumulator. It is slower. In Python, wrap the whole calculation in `with execution():` after `from furhud_ai.cpu import execution`. Importing the package alone does not activate this mode. Running the test suite directly without the launcher on macOS 15 can still fail the historical structure T comparison. Other supported hosts use ordinary matrix products. No reference, threshold or CPU thread setting is changed.


## التثبيت من المصدر · Source install

ابدأ في مجلد النسخة المحلية الذي يضم `pyproject.toml` و`requirements-cpu.txt` باستخدام CPython 3.12 وصدفة POSIX. ينزّل التثبيت تبعيات CPU ويتحقق من بصماتها. بعدها تعمل الأمثلة بلا اتصال أو مفتاح.

Start beside `pyproject.toml` and `requirements-cpu.txt` in the local source tree. Use CPython 3.12 and a POSIX shell. Installation fetches hash-checked CPU dependencies. Examples then run offline without keys.

**متطلبات المعالج في v0.2.0.** استخدم المفسّر الأصلي والقفل أدناه. يثبّت القفل PyTorch 2.16.0+cpu على Linux ARM64 بسبب مشكلة سابقة في ضرب المصفوفات. يبقى Linux x86_64 على 2.15.0+cpu وmacOS arm64 على 2.15.0. يحتاج Linux إلى glibc 2.28 أو أحدث. يتطلب الاسم البديل arm64 قبول وسم عجلة aarch64 وتوافر فحوص مرجعية مطابقة. اجتياز مضيف لا يشغّل النواة المتأثرة يثبت التوافق عليه فقط. توقّف عند تخطّي أي اختبار. تضمّ الحزمة أمثلة تعليمية فقط.

**CPU requirements for v0.2.0.** Use the native interpreter and the hash lock below. Linux ARM64 selects PyTorch 2.16.0+cpu for a matrix multiplication issue. Linux x86_64 retains 2.15.0+cpu and macOS arm64 retains 2.15.0. Linux requires glibc 2.28 or later. The arm64 alias still requires a compatible aarch64 wheel tag and matching reference tests. A passing run on a host without the affected kernel only establishes compatibility there. Stop on any skipped test. The distribution contains teaching examples only.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -I -m pip install --only-binary=:all: --require-hashes -r requirements-cpu.txt
python -I -m pip install --no-build-isolation --no-deps .
python -I -m pip check
python -I -m furhud_ai.cpu furhud_ai.ship
```

للتثبيت من عجلة محفوظة بجوار مجلد `source`، نفّذ الأوامر من داخله واستبدل سطر تثبيت النقطة فقط بالسطر التالي. احتفظ بالأمثلة المصاحبة للمصدر، فالأمر `ship` يقرأ `examples/ships.json` افتراضيًا.

If the wheel sits beside the `source` directory, work inside `source` and replace only the install line ending in `.` with the command below. Keep the source examples for `ship`, which reads `examples/ships.json` by default.

```sh
python -I -m pip install --no-deps ../furhud_ai-0.2.0-py3-none-any.whl
```

## فحص التثبيت · Verify the installation

نفّذ الأوامر الآتية في البيئة المفعّلة من خارج مجلد المصدر. تحقّق من الإصدار `0.2.0` وموقع الوحدة. يجب أن يكون الموقع داخل البيئة عند تثبيت العجلة وداخل شجرة المصدر عند التثبيت القابل للتحرير.

Run from outside the source directory in the same activated environment. Verify version `0.2.0` and the imported path. Expect the environment for a wheel and the source directory for an editable installation.

```sh
python -I -c "import furhud_ai, importlib.metadata as m; print(m.version('furhud-ai'), furhud_ai.__file__)"
python -I -m furhud_ai.experience_order --help
```

## تمرين المستشعر · Sensor exercise

```sh
printf '%s\n' XY AC 0 q | python -I -m furhud_ai.experience_order --interactive
python -I -m furhud_ai.experience_order --seed 211 --language en
python -I -m furhud_ai.experience_order --seed 211 --json
python -I -m furhud_ai.experience_order --threshold 0.25 --intervene
```

يعرض السطر الأول قرارًا ثم يخرج. شغّل `python -I -m furhud_ai.experience_order --interactive` للإدخال اليدوي. اختر `YX` و`CA` لتبديل الحزمتين كاملتين، أو `AA` للتكرار. غيّر عتبة الفاحص وراقب القرار. تبقى عتبة المتحكم صفرًا. اكتب `q` للخروج. أضف `--language en` للعرض بالإنجليزية.

The first line shows one decision and exits. Run `python -I -m furhud_ai.experience_order --interactive --language en` for manual input in English. Choose `YX` and `CA` to exchange the intact packets or `AA` for a repeat. Change the probe threshold and inspect the decision. The controller’s cut stays at zero. Enter `q` to exit.

تستهدف التبعيات macOS ARM64 وLinux ARM64 وLinux x86_64. راجع قيود [التحقق](tests/README.ar.md). لاختبار التثبيت من المصدر شغّل `sh scripts/check_install.sh` من جذره في بيئة جديدة منفصلة. يعيد السكربت تثبيت المصدر، فلا تستخدمه لفحص تثبيت عجلة قائمة.

The lock targets macOS ARM64 and Linux ARM64/x86_64. Check [verification limits](tests/README.md). To test a source install run `sh scripts/check_install.sh` from its root in a separate fresh environment. The script installs the source, so keep it separate from wheel checks.

[دليل القياس](docs/ar/experience-order.md) · [Measurement guide](docs/en/experience-order.md) · [ملاحظات النسخة · Version notes](RELEASE_NOTES.md)


## العودة إلى بيئة سابقة · Roll back safely

احتفظ ببيئة 0.2.0 منفصلة. للخروج منها استخدم `deactivate`. فعّل البيئة السابقة المحفوظة مع شجرتها المطابقة. عند غيابها، استخدم [مصدر 0.1.0](https://github.com/iz702/furhud-ai/tree/v0.1.0) في مجلد مستقل وبيئة جديدة بقفل تلك النسخة. شغّل فحوصها وسجّل النتيجة قبل استئناف العمل. قد تعود المشكلات العددية السابقة.

Keep the environments separate. Run `deactivate` and return to the preserved environment with its matching source. To rebuild it, use the [v0.1.0 source](https://github.com/iz702/furhud-ai/tree/v0.1.0) in a separate directory and install its own lock in a fresh environment. Run its checks and record failures before continuing. Earlier numerical issues may recur.

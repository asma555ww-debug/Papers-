# Three Complete Scientific Papers — Word, LaTeX, Code, Data & Figures

ثلاث أوراق علمية كاملة (نص إنجليزي) مع ملفات Word جاهزة، ومصادر LaTeX قابلة للتحرير، وأكواد Python تُنتج جميع الأرقام والنتائج، وبيانات حقيقية.

---

## 1) ملفات Word (جاهزة للفتح والتحرير في Microsoft Word)

المجلد [`Word/`](Word/):

| الملف | الورقة |
|---|---|
| `Wind-Wavelet-Analysis.docx` | An Adaptive Multiscale Wavelet Framework for Analyzing Observed Wind Speed Dynamics: Detecting Structural Shifts, Multiband Fluctuations, and Seasonal Variability with Reliable Uncertainty Quantification |
| `Fractional-Evolution-Solver.docx` | Adaptive Wavelet-Based Solver for Multidimensional Fractional Evolution Equations with a Posteriori Error Estimates |
| `Inverse-Problems-Regularization.docx` | A Regularization Framework for Nonlinear Ill-Posed Inverse Problems with Adaptive Regularization Parameter Choice |
| `Paper3_Structure_Preserving_Reaction_Diffusion.docx` | Structure-Preserving Numerical Framework for Nonlinear Reaction-Diffusion Systems |

جميع المعادلات في ملفات Word مكتوبة بصيغة `OMML` الأصلية في Word، فتظهر بمنظر رياضي احترافي وقابلة للتحرير مباشرة من محرر المعادلات في Word.

---

## 2) مصادر LaTeX (للتجميع على Overleaf أو أي محرر LaTeX)

- [`windpaper/main.tex`](windpaper/main.tex) — ورقة المويجات وتحليل سرعة الرياح
- [`paper8/main.tex`](paper8/main.tex) — ورقة الحل المويجي للمعادلات التطورية الكسرية
- [`paper9/main.tex`](paper9/main.tex) — ورقة التنظيم للمسائل العكسية سيئة الوضع

### طريقة التجميع على Overleaf
1. أنشئ مشروعاً جديداً (New Project → Blank Project).
2. ارفع ملف `main.tex` الخاص بالورقة مع مجلد `figs/` كاملاً (صور PNG و PDF).
3. المجمّع المطلوب: pdfLaTeX، مع حزم `amsmath`, `graphicx`, `booktabs`, `natbib` (كلها متوفرة افتراضياً على Overleaf).
4. اضغط Recompile — كل الأرقام الموجودة في النص مأخوذة فعلياً من ملفات `results*.json` المرفقة، لا يوجد أي رقم مُختلق.

---

## 3) الأكواد (تُنتج كل الأشكال والنتائج من الصفر)

| الورقة | الأكواد | المتطلبات |
|---|---|---|
| المويجات/الرياح | `wavelets.py`, `analysis.py` | numpy, pandas, scipy, statsmodels, matplotlib, pywt (PyWavelets) |
| المعادلات الكسرية | `femfrac.py`, `run8.py` | numpy, scipy, matplotlib |
| المسائل العكسية | `reg9.py`, `figs9.py` | numpy, scipy, matplotlib |

مثال تشغيل:
```bash
cd windpaper && python analysis.py
```
يُعيد التشغيل إنتاج جميع الأشكال في `figs/` وملفات النتائج `results*.json`.

## 4) البيانات الحقيقية

- [`windpaper/data/`](windpaper/data/) — بيانات سرعة الرياح اليومية من NOAA/GHCN (المحطات USW00014733 بافالو و USW00014739 بوسطن و USW00094728 نيويورك)، محمّلة من واجهة NOAA الرسمية. CSV بالأعمدة: `date`, `awnd` (متوسط الرياح اليومي mph).
- أوراق (8) و (9) تجريان على مسائل اختبار قياسية ذات حل تحليلي معروف، وتقارنان الحل العددي بالحل الدقيق مباشرة.

## 5) النتائج

- `windpaper/results.json`, `windpaper/paper_numbers.json`
- `paper8/results.json`
- `paper9/results9.json`

تحتوي على كل الأرقام التي تظهر في الجداول والأشكال داخل الأوراق.

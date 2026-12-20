# Error analysis

Test passages: 3,209 · errors: 370 (11.5%) · cases analysed below: 370


## Automatic categories

| category | count | share |
|---|---|---|
| ambiguous (authors nearly tied) | 230 | 62% |
| dialogue-heavy | 124 | 34% |
| other | 8 | 2% |
| short passage | 8 | 2% |

## Most frequent confusions (true → predicted)

| true author | predicted | count |
|---|---|---|
| ahmad_amin | rafii | 49 |
| ahmad_amin | haykal | 29 |
| aqqad | rafii | 26 |
| manfaluti | ahmad_amin | 23 |
| haykal | manfaluti | 20 |
| taha_hussein | rafii | 14 |
| ahmad_amin | aqqad | 13 |
| taha_hussein | mazini | 13 |

## Error rate per test book

| author | book | passages | error rate |
|---|---|---|---|
| ahmad_amin | فجر الإسلام | 200 | 38% |
| ahmad_amin | فيض الخاطر (الجزء الرابع) | 200 | 16% |
| aqqad | المرأة في القرآن | 200 | 26% |
| gibran | الأرواح المتمردة | 136 | 1% |
| hakim | الحب العذري | 39 | 0% |
| hakim | الحمير | 130 | 0% |
| hakim | الصفقة | 131 | 0% |
| haykal | زينب | 200 | 20% |
| haykal | ولدي | 200 | 4% |
| mahfouz | التنظيم السري | 178 | 0% |
| mahfouz | قلب الليل | 133 | 2% |
| manfaluti | النظرات | 200 | 24% |
| mazini | إبراهيم الكاتب | 144 | 6% |
| mazini | ثلاثة رجال وامرأة | 183 | 16% |
| rafii | حديث القمر | 158 | 3% |
| rafii | كتاب المساكين | 200 | 4% |
| taha_hussein | أوديب وثيسيوس | 200 | 8% |
| taha_hussein | بين بين | 177 | 7% |
| taha_hussein | تجديد ذكرى أبي العلاء | 200 | 16% |

## Examples (most confident errors first)

Excerpts are cut to 100 characters; the full text is in `error_analysis.csv` (git-ignored).

| id | true → pred | conf. | words | auto category | excerpt |
|---|---|---|---|---|---|
| ahmad_amin-6c8cdc3bdc-00199 | ahmad_amin → rafii | 0.43 | 202 | other | الحنفية وسعيد بن المسيب وغيرهم، ومن الطبقة الثالثة الحسن بن الحسن وعبد الله بن الحسن وأبا هاشم عبد ا |
| aqqad-2e4b209814-00174 | aqqad → rafii | 0.43 | 150 | dialogue-heavy | قال ابن عباس: ١ « فَعِظُوهُنَّ بالعلم والقرآن وَاهْجُرُوهُنَّ فِي الْمَضَاجِعِ حولوا عنهنَّ وجوهكم ف |
| ahmad_amin-66332f9f4a-00198 | ahmad_amin → rafii | 0.40 | 149 | other | ١٠ تاريخ الطبري جزء ٣ ص ٢٢٩٨. ١١ الأغاني ١٠: ٩. ١٢ الأغاني ١٠ ص ٢٩. ١٣ الأغاني ١: ٨٤. ١٤ ما يعول علي |
| ahmad_amin-6c8cdc3bdc-00089 | ahmad_amin → rafii | 0.39 | 193 | other | وربما كان أدق من ذلك أن تقول إنهما «تفاعَلا». هذا مختصر النواحي التي كان لها أثر للفرس في حياة العرب |
| ahmad_amin-6c8cdc3bdc-00063 | ahmad_amin → rafii | 0.39 | 201 | other | وتُدفع نقدًا أو متاعًا كثياب ونحوه، وقد كانت الجزية المعتادة دينارًا عن كل شخص في السنة أو ١٣ درهمًا |
| ahmad_amin-6c8cdc3bdc-00114 | ahmad_amin → rafii | 0.38 | 149 | other | ٥ البلاذري ص ٤٧٣. ٦ ويفسر الطبري الحكمة بالإضافة في القول والفعل. ٧ أي المال. ٨ أخرجه البخاري ومسلم. |
| aqqad-2e4b209814-00176 | aqqad → rafii | 0.34 | 139 | dialogue-heavy | والهجران، وقيل: معناه أكرهوهن على الجماع واربطوهن، من هجر البعير إذا شده بالهجار، وهذا من تفسير الثق |
| aqqad-2e4b209814-00175 | aqqad → rafii | 0.34 | 143 | dialogue-heavy | هذى، ومدد الكلمة، وما زالت تلك هجيراه وأهجيراه. والثالث: هجر البعير، إذا ربطه صاحبه بالهجار، وهو حبل |
| mazini-11e13c208d-00028 | mazini → hakim | 0.30 | 145 | ambiguous (authors nearly tied) | أرجو أن تغتفري لي ما أنا قائل. إن وجودك معي الآن على الأقل لا يكاد يجديني. وأنت في الخارج أنفع لى من |
| ahmad_amin-6c8cdc3bdc-00153 | ahmad_amin → haykal | 0.30 | 142 | ambiguous (authors nearly tied) | وقد وجدت نزعة من العصر الأول لتنظيم هذا الرأي من طريق الاستشارة، فقد أخرج البَغَويُّ عن ميمون بن مَه |
| aqqad-2e4b209814-00177 | aqqad → rafii | 0.30 | 142 | dialogue-heavy | يمكن بُعدها إلا بترك مضاجعتها. وقال معناه إبراهيم النخعي والشعبي وقتادة والحسن البصري، رواه ابن وهب  |
| aqqad-2e4b209814-00181 | aqqad → rafii | 0.30 | 149 | dialogue-heavy | بقول أو فعل. وهذا نهي عن ظلمهن بعد تقرير الفضل عليهن، والتمكن من ذلهن، وقيل: المعنى: لا تكلفوهن الحب |
| manfaluti-72b2551193-00003 | manfaluti → rafii | 0.29 | 149 | other | بشيءٍ هو أشبه الأشياء بما يترجمه بعض المترجمين من اللغات الأعجمية ترجمةً حرفية، فإن نَعيْتَ عليه غرا |
| ahmad_amin-6c8cdc3bdc-00115 | ahmad_amin → rafii | 0.29 | 195 | other | ٢٧ الجند: بليدة باليمن. ٢٨ رجعنا في نسب هؤلاء ومحل إقامتهم إلى ابن خلكان وأعلام الموقعين وطبقات ابن  |
| taha_hussein-f71a71e753-00167 | taha_hussein → mazini | 0.29 | 143 | other | شيءٍ من البُغْض. ولم أكن أَسْتَطِيع أن أُبغضه، بل لبثتُ وقتًا أمعن النظر إليه، ولكنه فتح إحدى عينيه  |
| ahmad_amin-6c8cdc3bdc-00163 | ahmad_amin → haykal | 0.28 | 130 | ambiguous (authors nearly tied) | الجزء السابع كانت الخلافة أول مسألة اشتد فيها الخلاف بين المسلمين، وتشعبت فيها آراؤهم، وتكوَّن حولها |
| ahmad_amin-66332f9f4a-00199 | ahmad_amin → rafii | 0.28 | 157 | ambiguous (authors nearly tied) | ٧٤ التعليك أن يشد يديه على ماله من بخله، فلا يقري منه ضيفًا ولا يعطي منه سائلًا، والهجمة مئة من الإب |
| aqqad-2e4b209814-00185 | aqqad → rafii | 0.27 | 147 | ambiguous (authors nearly tied) | بن مهدي عن أبي عوانة عن داود الأودي. وقوله تعالى: فَإِنْ أَطَعْنَكُمْ فَلَا تَبْغُوا عَلَيْهِنَّ سَب |
| rafii-a5bf007b52-00123 | rafii → taha_hussein | 0.27 | 142 | ambiguous (authors nearly tied) | ترى هذه المرأة أن كل حَسَن في أعمالها لا يكون إلا أحسنَ شيء، لأنها حسناء، ولكنها لا تُقِرُّ أبدًا أن |
| ahmad_amin-6c8cdc3bdc-00190 | ahmad_amin → rafii | 0.27 | 139 | ambiguous (authors nearly tied) | للحارث بن سُرَيح، وقد خرج الحارث هذا على بني أمية في خراسان، واتبعه كثير من أهلها، وكان يدعو إلى الع |
| aqqad-2e4b209814-00187 | aqqad → rafii | 0.27 | 138 | dialogue-heavy | واحدة منا ضربها بعود المشجب حتى يكسره عليها. ولا يخفى أن تحمل أذى النساء والصبر عليهن أفضل من ضربهن  |
| ahmad_amin-6c8cdc3bdc-00162 | ahmad_amin → rafii | 0.27 | 141 | ambiguous (authors nearly tied) | ١١ من أقدم من عمل ذلك البخاري في صحيحه، ومن خير ما ألف المحدثون كتاب نيل الأوطار للشوكاني، فقد ضمنه  |
| ahmad_amin-6c8cdc3bdc-00044 | ahmad_amin → rafii | 0.27 | 143 | ambiguous (authors nearly tied) | إجماعهم على أنه ليس بعربي، وما كان من شبه بين أمثال سليمان والأمثال العربية، وما أشرنا إليه من وجوه  |
| taha_hussein-f71a71e753-00186 | taha_hussein → mazini | 0.27 | 145 | ambiguous (authors nearly tied) | عليهم. هذا هو المجد الذي كسبته لنفسي والذي يربى على كل ما شيدت قديمًا من مأثرة، وهو مجد لم يبلغه هير |
| ahmad_amin-6c8cdc3bdc-00109 | ahmad_amin → haykal | 0.27 | 148 | ambiguous (authors nearly tied) | في مكة وهجرته، وحياته في المدينة وغزواته، وأعمال لأبي بكر، وفتوحات عمر ونحو ذلك، وكلها حوادث تاريخية |

## Manual review

Fill `manual_category` in `error_analysis.csv` for at least 20 rows, then summarise the categories and what they imply (more data? different features? label problems?) in the report.

Suggested manual categories (add your own):
- **topic / genre confusion** – the passage is about something typical of another author (e.g. politics, religion, rural life)
- **dialogue / colloquial** – mostly speech; style is flattened or dialect words appear
- **short or low-information** – too little text to carry style
- **shared register** – formal or archaic MSA that several authors use alike
- **narrative description** – generic scene-setting with no stylistic markers
- **book-specific** – the book's own vocabulary/characters pull toward another author
- **label or text noise** – editor's note, foreword, quotation from another writer, OCR/EPUB artefact

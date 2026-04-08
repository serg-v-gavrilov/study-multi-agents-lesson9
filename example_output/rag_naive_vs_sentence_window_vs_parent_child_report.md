# Порівняння підходів до RAG: naive, sentence-window та parent-child

> **Статус доказовості:** цей звіт підготовлено на основі 2 раундів дослідження та 2 раундів критики. Через обмеження доступу до web/docs у середовищі частина framework-specific джерел була **ідентифікована, але не machine-verified** у цій сесії. Тому висновки нижче подані з явним розділенням на: **підтверджені загальні принципи**, **інженерні евристики**, та **framework-aligned концепти з обережним рівнем довіри**.

## Executive summary

Якщо коротко:

- **Naive RAG** — найпростіший baseline: документи діляться на chunk’и, chunk’и індексуються, top-k шматків подаються в LLM. Це добрий старт і часто достатнє production-рішення.
- **Sentence-window** — пошук по дрібних одиницях (часто реченнях), але в LLM подається не лише знайдений фрагмент, а локальне вікно контексту довкола нього. Підходить, коли релевантний сигнал дуже локальний, а великі chunk’и дають шум.
- **Parent-child** — пошук по менших child chunks, але для генерації повертається більший parent context. Підходить для довгих структурованих документів, де потрібно шукати точково, а відповідати ширше.

### Практичний висновок
Немає універсально найкращого варіанту. У реальних системах результат часто сильніше залежить від:
- reranker,
- hybrid retrieval,
- embedding model,
- overlap,
- top-k,
- document preprocessing,
- context budget,
ніж від самої chunking-стратегії.

Тому найкраща послідовність така:
1. побудувати сильний **naive baseline**;
2. оцінити його на власному корпусі;
3. якщо проблема — локальна точність, тестувати **sentence-window**;
4. якщо проблема — нестача ширшого контексту, тестувати **parent-child**.

---

## 1. Що таке кожен підхід

## 1.1. Naive RAG

**Визначення:**
- fixed-size або просте semantic chunking;
- embedding для кожного chunk;
- vector retrieval top-k;
- ті самі retrieved chunks подаються в LLM.

**Спрощений pipeline:**

```text
Document -> Chunking -> Embeddings -> Vector Index -> Top-k Retrieval -> Prompt LLM -> Answer
```

**Суть:** одна й та сама одиниця використовується і для retrieval, і для generation.

### Переваги
- найпростіша імплементація;
- низька складність підтримки;
- передбачувана latency;
- добрий baseline для evaluation;
- часто достатній у поєднанні з overlap, hybrid retrieval та reranker.

### Недоліки
- chunk може бути **замалим** для збереження змісту;
- або **завеликим** і шумним для retrieval;
- не використовує документну ієрархію;
- залежить від вдалого вибору chunk size.

### Де зазвичай працює добре
- FAQ;
- короткі policy/docs;
- внутрішні knowledge bases;
- MVP та production-системи, де важлива простота.

---

## 1.2. Sentence-window retrieval

**Визначення:**
- retrieval виконується по дуже дрібних одиницях, часто по реченнях;
- у generation передається не лише знайдене речення, а сусідній контекст — **window**.

**Спрощений pipeline:**

```text
Document -> Sentence Split -> Sentence Embeddings -> Retrieve Best Sentence(s) -> Expand to Nearby Window -> Prompt LLM -> Answer
```

**Суть:** шукати дрібно, але читати трохи ширше.

### Практична логіка
Такий підхід корисний, коли:
- релевантний факт сидить в одному реченні;
- але відповідь потребує ще 1–3 сусідніх речень для умов, заперечень, уточнень.

### Переваги
- потенційно краща локальна точність retrieval;
- менше topic dilution, ніж у великому chunk;
- компактніший evidence set для LLM;
- корисний для fact lookup, policy clauses, definitional QA.

### Недоліки
- речення може бути занадто атомарним;
- легко втратити coreference, negation, caveats;
- не дуже підходить для таблиць, списків, OCR-артефактів, коду;
- індекс стає більшим;
- потрібно tuning window size.

### Де зазвичай має сенс
- юридичні та policy тексти;
- технічна документація;
- медичні або регуляторні тексти;
- лінійні prose-документи, де локальний контекст справді сусідній.

---

## 1.3. Parent-child retrieval

**Визначення:**
- для retrieval індексуються дрібні **child chunks**;
- для generation повертається більший **parent context**.

**Спрощений pipeline:**

```text
Document -> Parent Split -> Child Split -> Child Embeddings -> Retrieve Child Nodes -> Map to Parent -> Prompt LLM with Parent Context -> Answer
```

**Суть:** шукати по дрібних фрагментах, але відповідати з ширшого блоку тексту.

### Переваги
- кращий баланс між retrieval precision та contextual completeness;
- зменшує ризик, що релевантний фрагмент знайдено, але контексту для відповіді не вистачає;
- добре працює для довгих структурованих документів.

### Недоліки
- parent може підтягувати багато noise;
- складніший pipeline;
- більші вимоги до storage/indexing;
- складніше tuning;
- може зростати latency і token cost.

### Де зазвичай має сенс
- manuals;
- enterprise docs;
- SOP/process docs;
- contracts;
- research/technical long-form docs.

---

## 2. Порівняння за ключовими критеріями

> Нижче — **не універсальні закони**, а практичні евристики. Реальний результат залежить від корпусу й налаштувань pipeline.

| Критерій | Naive | Sentence-window | Parent-child |
|---|---|---|---|
| Retrieval granularity | fixed chunk | sentence / very small unit | child chunk |
| Context for generation | ті ж chunks | локальне вікно | parent chunk / larger section |
| Локальна точність | середня / залежить від chunk size | часто висока для фактів | часто висока |
| Повнота контексту | нестабільна | добра локально | часто краща для довгих docs |
| Ризик втрати контексту | середній/високий | нижчий локально | нижчий для section-level контексту |
| Ризик шуму | високий при великих chunks | низький/середній | середній/високий при великих parents |
| Latency | низька | низька/середня | середня |
| Prompt token cost | низький/середній | середній | середній/вищий |
| Index/storage overhead | низький | вищий | вищий |
| Complexity | низька | середня | вища |
| Найкращий стартовий use case | baseline/MVP | pinpoint retrieval | long structured docs |

---

## 3. Retrieval vs generation trade-off

Центральний компроміс такий:

- **дрібні retrieval units** краще локалізують релевантний сигнал;
- **більші generation units** краще зберігають зміст і умови;
- але більший контекст збільшує noise, latency і token cost.

### Що з цього випливає
- **Naive** змушує одну й ту саму одиницю бути одночасно доброю для search і synthesis.
- **Sentence-window** розділяє ці задачі частково: retrieval дрібний, generation локально розширений.
- **Parent-child** розділяє їх сильніше: retrieval дрібний, generation може бути section-like.

---

## 4. Коли що обирати

## 4.1. Коли обирати naive

Обирайте **naive**, якщо:
- потрібен швидкий і простий старт;
- документи короткі або помірно структуровані;
- baseline already good enough;
- основні проблеми не в chunking, а в OCR, embeddings, reranking або metadata;
- важлива predictability і низька latency.

### Практичне правило
Спочатку майже завжди варто побудувати **сильний naive baseline**:
- paragraph/fixed-size chunking;
- overlap;
- hybrid retrieval;
- reranker;
- evaluation harness.

---

## 4.2. Коли обирати sentence-window

Обирайте **sentence-window**, якщо:
- відповіді часто містяться в 1–2 реченнях;
- великі chunks дають багато нерелевантного тексту;
- у документах важливі локальні уточнення;
- prompt budget обмежений;
- корпус переважно prose/text-first.

### Типові сигнали, що цей підхід може допомогти
- retrieval знаходить “майже те місце”, але відповідь тонe в зайвому тексті;
- paragraph-level chunks занадто broad;
- потрібен evidence-style grounded answer.

---

## 4.3. Коли обирати parent-child

Обирайте **parent-child**, якщо:
- документи довгі й чітко структуровані;
- правильний fragment часто знайдений, але відповіді бракує умов чи broader section context;
- важливі section-level relationships;
- потрібно шукати granularly, але відповідати осмисленим більшим блоком.

### Типові сигнали, що цей підхід може допомогти
- retrieved chunk correct but insufficient;
- абзац чи підрозділ кращий generation unit, ніж sentence чи fixed chunk;
- є heading/subheading structure, яку можна використати.

---

## 5. Типові помилки та edge cases

## 5.1. Коли sentence-window не допомагає
- таблиці;
- форми;
- OCR/PDF з поганим segmentation;
- код;
- списки та policy matrices;
- wiki-like graph docs, де релевантність не локально сусідня.

### Чому
Бо “сусідні речення” не завжди дорівнюють “логічно потрібний контекст”.

## 5.2. Коли parent-child дає забагато шуму
- parent chunks надто великі;
- child match випадковий або слабкий;
- кілька child’ів тягнуть багато великих parent’ів;
- prompt переповнюється довгими parents.

## 5.3. Коли naive достатній навіть у production
- добре структуровані внутрішні docs;
- FAQ/policy base;
- середній обсяг корпусу;
- є strong reranker;
- використовується hybrid search;
- long-context model добре тримає шум;
- вигода від складнішого retrieval не виправдовує складність.

---

## 6. Що може спотворити порівняння: confounders

Різниця між підходами часто менша, ніж вплив інших факторів.

### Найважливіші confounders
- **Rerankers** — можуть зробити naive retrieval дуже сильним.
- **Hybrid retrieval (BM25 + dense)** — особливо важливий для термінів, кодів, назв.
- **Chunk overlap** — зменшує шкоду меж chunk’ів, але збільшує redundancy.
- **Embedding model** — критично впливає на короткі segment’и.
- **top-k** — дуже змінює recall/noise balance.
- **Context-window budget** — великий budget зменшує ціну coarse chunks.
- **Long-context LLMs** — можуть зробити larger-context approaches життєздатнішими.
- **Query transformations** — multi-query, rewrite, decomposition іноді дають більший виграш, ніж зміна chunking.
- **Preprocessing quality** — OCR cleanup, layout parsing, table extraction часто важливіші за retriever design.

---

## 7. Як чесно оцінювати підходи

## 7.1. Retrieval metrics
- **Recall@k**
- **MRR**
- **nDCG@k**
- **Hit@k**

Для parent/hierarchical корисно дивитися ще:
- child-level recall;
- parent-level recall;
- evidence coverage after expansion/merge.

## 7.2. Answer metrics
- **Faithfulness / groundedness**
- **Answer relevancy**
- **Completeness**
- **Citation accuracy**
- **Factual consistency**

## 7.3. Operational metrics
- retrieval latency;
- reranking latency;
- end-to-end latency;
- prompt tokens;
- retrieved tokens;
- index size;
- ingestion time;
- storage cost;
- cost per query.

## 7.4. Fair comparison design
Фіксуйте однаковими:
- embedding model,
- vector store,
- reranker,
- top-k,
- LLM,
- prompt template,
- evaluation set.

І змінюйте лише:
- chunking strategy,
- retrieval granularity,
- expansion/merge policy.

---

## 8. Практичний decision framework

### Якщо проблема така → що пробувати

- **“Ми не можемо швидко запустити систему”** → `naive`
- **“Ми знаходимо релевантний факт, але контекст надто шумний”** → `sentence-window`
- **“Ми знаходимо правильне місце, але відповіді бракує ширшого контексту”** → `parent-child`
- **“У нас таблиці / OCR / code / non-linear docs”** → спершу покращити preprocessing і structure-aware parsing, а не лише змінювати retrieval pattern
- **“Baseline уже хороший”** → залишитись на `naive`, якщо виграш від складності не окупається

---

## 9. Рівень доказовості по ключових тезах

## Підтверджені загальні принципи
- менші retrieval units часто краще локалізують релевантний сигнал;
- більший generation context часто краще зберігає зміст;
- hybrid retrieval та reranking мають великий вплив на якість.

## Інженерні евристики
- sentence-window часто корисний для local fact retrieval;
- parent-child часто корисний для long structured docs;
- naive часто достатній, якщо baseline уже сильний.

## Framework-aligned, але не fully verified у цій сесії
- LangChain `ParentDocumentRetriever` як концепт parent retrieval;
- LlamaIndex `SentenceWindowNodeParser`;
- LlamaIndex `HierarchicalNodeParser`;
- LlamaIndex `AutoMergingRetriever`.

---

## 10. Source audit table

| Джерело | Тип | Що підтверджує | Freshness | Machine-verified у цій сесії | Рівень довіри |
|---|---|---|---|---|---|
| LangChain Parent Document Retriever | official docs URL | existence of parent-document retrieval concept | актуальний URL identified | ні | середній |
| LlamaIndex SentenceWindowNodeParser | official docs URL | existence of sentence-window concept | актуальний URL identified | ні | середній |
| LlamaIndex HierarchicalNodeParser | official docs URL | existence of hierarchical parsing concept | актуальний URL identified | ні | середній |
| LlamaIndex AutoMergingRetriever | official docs URL | existence of merge-to-parent style retrieval concept | актуальний URL identified | ні | середній |
| Microsoft Azure Architecture Center (RAG IR guide) | vendor architecture guidance | retrieval design / evaluation framing | 2025 згадка в KB | частково через KB | середній |
| ColBERT paper | academic | reranking / retrieval strength as confounder | 2020 | так/стабільне джерело | високий |
| In-Context Retrieval-Augmented Language Models | academic | broader RAG/retrieval framing | 2023 | так/стабільне джерело | високий |

---

## 11. Джерела

### Офіційні docs (identified, але не machine-verified у цій сесії)
1. LangChain — Parent Document Retriever  
   https://python.langchain.com/docs/how_to/parent_document_retriever/

2. LlamaIndex — SentenceWindowNodeParser  
   https://docs.llamaindex.ai/en/stable/module_guides/loading/node_parsers/modules/#sentencewindownodeparser

3. LlamaIndex — HierarchicalNodeParser  
   https://docs.llamaindex.ai/en/stable/module_guides/loading/node_parsers/modules/#hierarchicalnodeparser

4. LlamaIndex — AutoMergingRetriever  
   https://docs.llamaindex.ai/en/stable/module_guides/deploying/query_engine/retriever_modes/#automergingretriever

### Підтримувальні джерела
5. Microsoft Azure Architecture Center — Information retrieval for RAG  
   (згадка знайдена в локальній базі, датована 2025)

6. Khattab, Zaharia (2020) — ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction over BERT  
   https://dl.acm.org/doi/10.1145/3397271.3401075

7. Ram et al. (2023) — In-Context Retrieval-Augmented Language Models  
   https://aclanthology.org/2023.tacl-1.75/

---

## Висновок

Найкраще дивитися на ці три підходи не як на “рівні еволюції”, а як на **різні retrieval patterns** під різні типи корпусів і питань:

- **Naive** — простий і часто достатній.
- **Sentence-window** — корисний, коли треба точніше попадати в локальний факт і не тягнути багато зайвого тексту.
- **Parent-child** — корисний, коли треба поєднати точний пошук із ширшим section-level контекстом.

Для практики головне не вибрати “модніший” підхід, а провести **локальне eval-порівняння** на вашому корпусі з однаковими умовами тесту.

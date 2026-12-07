# Dutch Find Anything search

English is the default. To enable offline Dutch search, add this to `config.yaml` and restart Keystone.

```yaml
search:
  language: nl
  translation:
    enabled: true
    backend: dictionary
```

Keystone parses time expressions in the controller's timezone and translates the visual terms before they reach CLIP. Translation keeps the configured CLIP model, Protect RAM tags, and search response format. Existing event embeddings can be reused with the same model.

| Example | What Keystone searches for |
| --- | --- |
| `rode auto`, `witte bestelbus` | Red car, white van |
| `zilveren auto`, `zilvergrijze auto` | Silver car |
| `persoon met blauwe jas`, `man met rugzak` | Person wearing a blue jacket, man with a backpack |
| `bezorger met pakket` | Delivery person with a package |
| `zwarte kat gisteren` | Black cat, during yesterday in the controller's timezone |
| `witte Tesla vorige week` | White Tesla, Monday through Sunday of the previous calendar week |
| `hond afgelopen nacht` | Dog, from 18:00 yesterday through 06:00 today, up to the current time |
| `fietser afgelopen twee uur` | Cyclist, during the previous two elapsed hours |
| `persoon op een fiets gisteren` | Person on a bicycle, during yesterday in the controller's timezone |
| `rode auto gisteren tussen 14 en 16 uur` | Red car, yesterday between 14:00 and 16:00 |
| `bestelbus op 03-12-2026`, `bestelbus gisteren om 15:30` | Van on 3 December 2026 or within five minutes of 15:30 yesterday |

Other supported expressions include `vandaag`, `eergisteren`, `vanochtend`, `vanmiddag`, `vanavond`, `gisteravond`, `deze week`, `afgelopen weekend`, `drie dagen geleden`, `van maandag tot en met woensdag`, and `in november`. Dutch dates are day first and accept `-` or `/` as separators. For `vannacht`, Keystone uses the most recent overnight period (18:00–06:00) and caps it at the current time. An explicit clock range or point narrows that window. For example, `afgelopen nacht tussen 23 en 02 uur` starts before midnight and ends the following morning.

Rolling durations and the tolerance around an exact time use elapsed time. Calendar days and overnight periods use the controller's local clock. At a daylight-saving transition, clock ranges use the first occurrence for a repeated start and the last occurrence for a repeated end. An exact or approximate point uses the first occurrence. A skipped clock time resolves to the first valid instant after the gap. If a clock constraint has no elapsed time or would require two separate overnight intervals, Keystone returns a search error.

## Translation and language selection

- `dictionary` covers common camera objects, colours, clothing, actions, and inflections. It leaves unsupported words in the query and runs locally without additional models. Keystone preserves recognized multiword names and identifiers. Known vehicle brands can still be paired with colours, as in `Witte Tesla`. For unknown names that resemble descriptions or time expressions, use quotes to preserve the entire phrase.
- `none` or `translation.enabled: false` keeps the original visual text while still parsing Dutch times when Dutch is selected.
- `ollama` uses an installed text-generation model that can translate Dutch into English and produce structured JSON through Ollama's native chat API. It sends the visual text only. If Ollama also provides event descriptions, blank Ollama fields reuse `vision.base_url` and `vision.model`. Set `search.translation.ollama.model` to an installed small multilingual model to select a separate translator. With another vision provider, set the translation model explicitly. A blank endpoint in that case uses `http://127.0.0.1:11434`. Vision provider names such as `OLLAMA` are case-insensitive. See [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs).
- `language: auto` looks for Dutch vocabulary and time expressions, including in mixed queries. Dutch time expressions can set a filter while the English visual text goes directly to search. Short queries such as `auto` are ambiguous, so they use `auto_default_language` (English by default). For consistently Dutch searches, use `language: nl`.

For a Dutch clock with a named daypart, a bare hour takes its meaning from the daypart. For example, `gisteravond om acht uur` selects 19:55–20:05 yesterday and `vanavond tussen 7 en 9 uur` selects 19:00–21:00 today. A leading zero or an hour with minutes (such as `08:00`) makes the time explicit. A clock that contradicts its daypart returns a query error.

Calendar cutoffs use controller-local days. `voor 2 maart` and `tot 2 maart` end at the start of March 2, `vanaf 2 maart` starts at the start of that day, and `na 2 maart` starts at the following midnight. `van 2 tot 5 oktober` includes both dates. A cutoff in minutes or hours uses elapsed time, so `na 2 uur geleden` selects the two hours up to now.

For ambiguous slash dates in mixed queries, `on 3/12/2026` follows the native English parser (March 12) and `op 3/12/2026` uses Dutch day-first order (December 3). A bare slash date follows the selected parsing language. Dutch and automatic search accept equivalent Unicode spellings, including composed or decomposed accents in `één uur geleden` and configured vehicle nicknames.

On a cold semantic tag cache, queries initially use lexical RAM-tag matching while the index builds. Search requests can acquire the inference slot between index batches. The same text embedding model is used throughout.

Protect replies follow request order. Translation can run while an earlier search prepares its reply. If translation is holding up the first reply and another request is waiting, Keystone gives it a short grace period before using the configured fallback. The translation can finish in the background within its normal timeout and cache a successful result.

Keystone checks for common negation words such as `niets` and `niks` in the source and translation. This heuristic catches some dropped or added negation. Negation scope and exclusion of objects remain limitations of CLIP search.

The environment variables below override the corresponding YAML settings.

| YAML setting | Environment variable | Default |
| --- | --- | --- |
| `search.language` | `KEYSTONE_SEARCH_LANGUAGE` | `en` |
| `search.auto_default_language` | `KEYSTONE_SEARCH_AUTO_DEFAULT_LANGUAGE` | `en` |
| `search.translation.enabled` | `KEYSTONE_SEARCH_TRANSLATION_ENABLED` | `false` |
| `search.translation.backend` | `KEYSTONE_SEARCH_TRANSLATION_BACKEND` | `dictionary` |
| `search.translation.fallback_to_original` | `KEYSTONE_SEARCH_TRANSLATION_FALLBACK_TO_ORIGINAL` | `true` |
| `search.translation.timeout_seconds` | `KEYSTONE_SEARCH_TRANSLATION_TIMEOUT_SECONDS` | `5` |
| `search.translation.cache_size` | `KEYSTONE_SEARCH_TRANSLATION_CACHE_SIZE` | `256` |
| `search.translation.ollama.base_url` | `KEYSTONE_SEARCH_TRANSLATION_OLLAMA_BASE_URL` | empty |
| `search.translation.ollama.model` | `KEYSTONE_SEARCH_TRANSLATION_OLLAMA_MODEL` | empty |

## Troubleshooting Dutch search

- For Dutch terms that stay untranslated, check that translation is enabled and that `language: nl` selects the expected parser. Try a simple query such as `rode auto` first. The dictionary covers common camera vocabulary and can leave unfamiliar words or constructions in Dutch.
- If `fietser` produces broad vehicle matches, try `persoon op een fiets`. The English equivalent `person on a bicycle` makes both the person and the bicycle explicit.
- If the time window looks wrong, check the Protect controller timezone and try a single explicit expression such as `gisteren tussen 14 en 16 uur`. Keystone returns one contiguous time window per search.
- If Ollama times out or returns an invalid response, the default fallback searches the original visual text with the parsed time window. Check that the selected model is installed and that Keystone can reach the endpoint. A cold model may take longer than the default five seconds. Disabling `fallback_to_original` returns the standard Protect search error on translation failure. Successful translations are cached in memory. Set `cache_size: 0` to disable the cache or adjust the timeout up to 60 seconds.

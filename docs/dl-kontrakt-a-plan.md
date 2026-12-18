# Kontrakt a plán produkčního DL kroku

Datum zápisu: 2026-11-03. Stav: přímý vstup train/val do traineru po merge splitteru; předchozí převod byl odstraněn.

## SCRUM-262 – výstup loaderů (2026-12-18)

Výchozí commit `4a9adc1`, pracovní změny na `feature/SCRUM-262-Fix-data-loader`.

- [x] [IDataLoader](../src/types/interfaces/data_loader.py) vrací `StepResult[RawDataDTO[Signal]]`.
  [RawRecordingDTO](../src/types/dto/load/raw_data_dto.py) vyžaduje typovaný signál a metadata zdroje.
  Kontrola MNE patří [adaptérům](../src/impl/data_loader/util/mne_metadata.py). Novou reprezentaci lze předat
  přes port bez importu MNE. Pro zpracování jinou knihovnou je potřeba kompatibilní preprocessing.
- [x] [RawPreprocessor](../src/impl/raw_preprocessing/raw_preprocessing.py) přenáší ID do stávajícího
  `RecordingDTO.metadata["recording_id"]`. [Oba splittery](../src/impl/split/splitter_extraction.py) jej používají
  při rekonstrukci, aby nesloučily různé soubory stejné osoby bez session a runu. Výběr indexů se nemění.
  ID lokálního souboru je absolutní URI. Přesun souboru mění ID, přepsání obsahu na stejné cestě nikoli.
- [x] [RawInputStage](../src/pipeline/raw_input_stage.py) váže konfiguraci zdroje, loader a preprocessing přes
  společný typ signálu. [StageFactory](../src/pipeline/stage_factory.py) před načtením ověří registrovanou dvojici
  konfigurace a loaderu a podporovaný MNE preprocessing. Nová rodina adaptérů vyžaduje rozšíření této kontroly.
  Všechny tři režimy pak volají stejný port a přebírají stávající `RawPreprocessedDTO`.
- [x] [Regresní testy](../tests/unit/test_loader_contract.py) ověřují import v čistém procesu, přenos `bytes`,
  chybnou registraci, opakované načtení, duplicity, dvě nahrávky FIF, raw augmentaci a simulovanou odpověď MOABB.
  Prošlo 326 testů, Ruff a cílený mypy portů, DTO a nového kroku. Mypy odmítl záměnu signálu i konfigurace
  v samostatné typové zkoušce. V src zůstalo 180 chyb proti 183 před propojením a 197 na výchozím commitu.
  MNE nemá v tomto prostředí typové informace, proto jeho adaptér dál kontroluje signál za běhu.
- [x] Syntetická data prošla trénováním ML a DL, dvoufoldovým benchmarkem a experimentem s uloženým LDA
  nad novým FIF. Při shodě zdroje experiment zastavilo LEAK-005, CLI přesto vrátilo 0 (samostatná chyba).
- [ ] ID nahrávky neodliší původní trialy. Kontrola příbuzných oken, fit ICA a AutoReject podle protokolu
  a skutečný běh MOABB zůstávají mimo toto ověření.

## Statická kompatibilita konfigurace pipeline (2026-12-08)

- [x] Přesunout kontroly kompatibility modelu a traineru, EEGNetu a splitteru, režimu a ukládání artefaktů z
  `ExperimentConfig` do deklarativních pravidel `PROT-003` až `PROT-005`. Blokují před sestavením pipeline při každém
  zapnutém stupni přísnosti. Při `protocol.rigor: none` se katalog nevyhodnocuje.
- [x] Ověřit 312 pytest testů, Ruff včetně E501, formátování a cílené mypy pro `ExperimentConfig`. Ověřit přes CLI,
  že EEGNet benchmark při `exploratory` skončí na `PROT-004` se statickým reportem.

## Metodologické kontroly EEGNetu (2026-12-08)

- [x] Přidat `SEL-101` pro dominanci jedné třídy ve val při výběru epochy podle accuracy. Výchozí hranice je 80 %.
- [x] Přidat `EVAL-102` pro chybějící trénovací třídy v testu s více třídami. Test s jedinou třídou řeší `EVAL-101`.
  Obě nová pravidla běží před augmentací a při `standard` a `publication` mají závažnost `warn`.
- [x] Odmítnout režim `benchmark` s EEGNetem a konfigurace bez explicitního train a val při validaci konfigurace.
  Odstranit zastaralé `SEL-001`. Zachovat stávající varování traineru o třídách chybějících ve val.
- [x] Nastavit deterministické algoritmy nezávisle na volitelném seedu. Při chybějícím seedu trainer vypíše varování.
- [x] Ověřit 302 pytest testů, Ruff včetně E501 a kontrolu formátování. Cílené mypy hlásí jedinou chybu kvůli
  chybějícím typovým stubům MNE u stávajícího importu.

## Síťový fallback integračního workflow (2026-11-21)

- [x] Před MOABB smoke testy připravit raw soubory podle všech MOABB smoke konfigurací.
  Při chybě spojení, timeoutu nebo HTTP 408/429/5xx spustit existující syntetické ML/DL smoke scénáře.
  Jiné chyby ani selhání následného preprocessingu a trénování fallback neaktivují.
- [x] Fallback označit warningem a zápisem do GitHub job summary: skutečná MOABB integrace nebyla ověřena.
  Hlavní CI už používá syntetická data a nemění se. Instalace závislostí dál potřebuje síť.
- [x] Ověřit 169 pytest testů, oba skutečné syntetické smoke běhy, Ruff včetně E501,
  formátování nových souborů, YAML a shellovou syntaxi i větvení workflow pro návratové kódy 0/75/1.
  Cílený mypy neprošel pouze kvůli chybějícím typovým stubům MOABB a requests (6 hlášení);
  nové závislosti ani potlačení kontrol nebyly přidány. Běh na GitHub runneru nebyl proveden.

## Merge main do DL větve (2026-11-18)

- [x] Při přípravě GitHub workflows sladit všech pět smoke konfigurací s novými cestami splitterů
  a oddělenými training/cross-validation evaluátory z main.
- [x] Opravit čtení `shuffle` při vypnuté augmentaci v trénovací a evaluační pipeline.
  Konfigurace `AugmentationConfigNone` toto pole nemá; bez augmentace se data nepřehazují.
  Oba syntetické smoke běhy (ML a DL) prošly včetně exportu modelu a ověření načteného EEGNetu;
  celá sada má nadále 157 úspěšných testů a Ruff kontrola celého projektu prošla.
- [x] Sloučit `origin/main` (`6e88602`) do `feature/Analyze-DL-methodology`; při textovém konfliktu
  v testu továrny mají přednost změny z main, včetně nového `TrainingEvaluator`.
- [x] Odstranit neplatné importy a registraci již smazaného `EEGNetModelTrainer` v továrně a testu.
  Továrna pokus o foldové trénování EEGNetu výslovně odmítá. ML foldy a nové evaluátory z main zůstávají.
- [x] Ověřit celou testovací sadu: `.venv/bin/python -m pytest -q --tb=short` — 157 testů prošlo.
  Ruff, E501 a kontrola formátování továrny a jejího testu prošly; `git diff --check` prošel.
- [x] Spustit cílený mypy s `--follow-imports=silent` na `src/pipeline/stage_factory.py`.
  Kontrola neprošla: 20 chyb kvůli přiřazení `None` do `ExperimentConfig` a návratovým hodnotám `Any`
  z dynamické registrace. Stejných 20 chyb obsahuje i verze továrny z `origin/main`, porovnaná
  ve stejném prostředí; ta navíc odkazuje na odstraněný EEGNet trainer. Typování továrny se zde nepřepisuje.

## Odstranění foldové metriky a verze DL exportu (2026-11-07)

- [x] Odstranit z EEGNetModel historický klíč `fold_accuracy`; každé volání `validate()` zapisuje
  accuracy val sady do `validation_accuracy`. Dříve tento správně pojmenovaný seznam zůstával prázdný.
- [x] Zavést společnou definici formátu a verze pro serializer a loader. Nový checkpoint má
  `format="eegnet_checkpoint"` a explicitní `format_version=2`; verze je také v metadatech artefaktu.
- [x] Loader podporuje pouze verzi 2. Verzi 1, neznámou, chybějící nebo neplatně typovanou verzi
  odmítne před konstrukcí sítě; nenahrazuje ji výchozí hodnotou a neprovádí tichou migraci.
- [x] Ověřit historii, ukládání/načítání a odmítání verzí. Celá sada: 154 testů prošlo;
  cílený mypy (6 souborů), Ruff včetně E501 a kontrola formátování prošly.

Jde o výslovně novou hranici kompatibility exportu. Samotná historie není součástí checkpointu v1 ani v2;
ukládá se samostatným artifact saverem. Změna metriky nemění architekturu, váhy ani trénovací výpočet.
Společné `TrainedModelDTO` nadále obsahuje volitelné `fold_idx` pro ML; DL jej nenastavuje a neserializuje.
ML foldy, splittery a jejich vyhodnocení zůstávají zachované. Tento zápis nahrazuje starší informaci
o zachování verze formátu při přepisu ze stejného dne; staré checkpointy vyžadují starší loader.


## Přepis DL podle coding konvencí (2026-11-07)

Aktuální zadání zahrnuje přepis DL větve a ověření shody s posledními reálnými běhy.
Veřejné DTO, train/val hranice traineru a samostatná testovací evaluace zůstávají zachované.

- [x] Upravit trainer, smyčku a EEGNetModel; oddělit výpočet batch loss, aktualizaci vah a agregaci metrik.
- [x] Zpřesnit typy validace, továrny, konstrukce sítě, stavu modelu a checkpointu bez nového adaptéru DTO.
- [x] Upravit serializer a loader; zachovat metadata PyTorch state dictionary. Novou verzi exportu určuje zápis výše.
- [x] Ověřit výběr nejstarší nejlepší epochy, obnovu vah a izolaci validačního průchodu.
- [x] Spustit celou sadu včetně souběžné změny exportu: 154 testů prošlo; cílený mypy a Ruff včetně E501 prošly.
- [x] Znovu připravit BNCI2014_001 a ověřit přesnou shodu hashů train, val, test a augmentovaného train
  s oběma běhy ze 4. listopadu.
- [x] Dokončit 15epochové běhy a porovnat číselnou historii, váhy, predikce a metriky; všechny jsou přesně shodné.

Výsledek finální verze 2: běžný split accuracy 87,258687 %, osoba 8 accuracy 96,875 %.
Vstupní hashe, číselné historie, vybrané váhy a testovací predikce jsou přesně stejné jako 4. listopadu;
maximální rozdíl pravděpodobností je 0. Přejmenování validační metriky se v porovnání mapuje explicitně.
Podrobnosti a meze jsou v `reviews/dl-refactor-2026-11-07/report.md`.

Reprodukční skripty jsou v `reviews/dl-refactor-2026-11-07/`, průběžné artefakty a záznam původních zdrojů
v `outputs/dl-refactor-2026-11-07/`. Tento přepis nemění splitter, preprocessing ani parametry učení.

## Ověření výkonu na vstupu z 15. května (2026-11-04)

Aktuální pracovní strom byl ověřen na BNCI2014_001, osobách 1–9 a stejném uloženém nastavení
preprocessingu a parametrů EEGNetu (15 epoch). Dva dokončené běhy používají současné komponenty,
předzpracování po osobách kvůli chybě nedostatku místa při společném běhu.

- Osoba 8, stejná vyhodnocovaná osoba jako historicky: test accuracy 96,875 % (279/288), stejně
  jako původní validační accuracy. Současná val je ze zbývajících osob a vybírá 14. epochu.
- Běžný současný GeneralSplitter: test accuracy 87,2587 %, F1 macro 87,2214 % na 518 epochách.
  Výsledek na jiné směsi osob není přímým důkazem regrese proti historické osobě 8.
- Potvrzeno, že konfigurace poměrů 70/10/20 vytvoří přibližně 72/8/20. Validation fraction se
  počítá až ze zbytku po testu. V tomto ověření nebyl splitter upraven.
- Oba modely byly uložené, načtené a prošly současnou kontrolou shody predikcí na val.

Podrobnosti, meze srovnání, konfigurace a reprodukční skripty jsou v
`reviews/dl-performance-2026-11-04/report.md`; číselné artefakty v `outputs/dl-performance-2026-11-04/`.
Výsledky jsou jednorázové, nejde o důkaz shody historických vah ani výkonu napříč seedy.

## Odstranění foldového trénování pouze z EEGNetu (2026-11-04)

Na výslovné zadání uživatele je smazán `EEGNetModelTrainer`, jeho import a registrace ve StageFactory
a obě konfigurace `training_dl_fold.yaml`. `EEGNetConfig` a aktivní DL konfigurace již neobsahují
`fold_training`. Továrna pokus o vytvoření foldového EEGNet traineru odmítne s konkrétní chybou;
EEGNet dál používá pouze `FinalEEGNetTrainer` s train/val a samostatnou finální evaluací na testu.

ML implementace a jejich konfigurace, společné foldové DTO, splitter a foldová evaluační pipeline se nemění.
Aktivní DL smoke konfigurace používají cestu `split: training/general` z mergnuté větve.
Starší pole `fold_training` v konfiguraci checkpointu Pydantic při načtení ignoruje; žádné foldové trénování
tím nelze aktivovat. Test pokrývá kompatibilitu této starší konfigurace.

Ověření: testy konfigurace a továrny — 43 testů prošlo, včetně kompozice obou aktivních DL smoke konfigurací.
Finální ověření: `.venv/bin/python -m pytest -q --tb=short` — 133 testů prošlo, Ruff kontrola prošla.
Přidané Python řádky splňují limit 120 znaků; ML implementace ani jejich konfigurace nejsou mezi změněnými soubory.

## Jednoduché ověření serializace na val (2026-11-04)

Na zadání uživatele `FinalEEGNetTrainer` předává celou ověřenou val sadu v novém volitelném poli
`TrainedModelDTO.verification_data`. Nepoužívá se výřez prvních osmi epoch ani syntetická dávka.
`EEGNetModelSerializer.save()` spočítá referenční štítky a pravděpodobnosti, zavolá původní ukládání
v `_save_checkpoint()`, z vráceného `SavedArtifactsDTO` získá adresář artefaktů a načte model přes
stávající `EEGNetModelLoader.load(artifact_directory, run_ctx)`.

Načtený model zpracuje stejnou val sadu. Štítky se porovnávají přesně, pravděpodobnosti se stejným tvarem
a tolerancí `rtol=1e-5`, `atol=1e-6`, bez povolení NaN. Neshoda vyvolá výjimku a serializer nevrátí úspěšný výsledek.
Checkpoint již může být na disku; tento jednoduchý postup nezavádí atomické ukládání ani nový proces.
Kontrolní data se do checkpointu nezapisují a nenahrazují finální testovací evaluaci.

Pipeline ani loader se nemění. `ArtifactSaver` pouze předá existující `RunContext` serializeru přes nový
volitelný parametr společného `save()`; EEGNet ho k ověření vyžaduje, sklearn jej může ignorovat.
Standardní umístění checkpointu zůstává `adresář_artefaktů/models/eegnet.pt`.

Vstupní politiku serializace nyní drží samostatné Pydantic schéma `ValidatedEEGNetSerializationInput`
v `serialization_input_schema.py`. Vyžaduje skutečný EEGNetModel, LearningDataset s alespoň jedním příkladem
a RunContext. Serializer schéma vytvoří na začátku `save()` a používá jeho ověřené hodnoty.
Duplicitní kontrola typu modelu byla odstraněna i z privátního ukládání; chyby vstupu jsou Pydantic ValidationError.
Po této úpravě prošlo všech 130 testů a Ruff s limitem 120 znaků.

Ověření: `.venv/bin/python -m pytest -q --tb=short` — 129 testů prošlo. Test skutečného EEGNetu používá
reálný serializer i loader; další testy ověřují odmítnutí změněných výsledků, chybějících dat a kontextu,
předání celé val sady, předání kontextu z ArtifactSaveru a zachování sklearn ukládání. Ruff prošel.

## Vážená agregace loss (2026-11-03)

Trénovací i evaluační smyčka váží průměrnou loss každého batche poměrem skutečného počtu příkladů
k nastavené velikosti batche. Plný batch má váhu 1, menší poslední batch odpovídající zlomek.
Výsledná loss je součet vážených loss dělený součtem vah. Jde o průměr přes příklady při současné
nevážené CrossEntropyLoss; `backward()` dál používá původní průměrnou loss jednotlivého batche.
Výpočet accuracy ani výběr epochy podle validační accuracy se nemění.
Ověření: celá sada — 120 testů prošlo. Regresní testy porovnávají výsledek s přímým průměrem přes příklady
pro train/validate/evaluate, plné i menší batche a ověřují zachování gradientu posledního batche.

## Numerická validace vstupu (2026-11-03)

EEGNet při převodu vstupu do tensoru ověřuje konečnost po převodu na `float32`, kladné rozměry
a shodu počtu kanálů a vzorků s modelem. Při zapnuté normalizaci ověřuje i konečnost průměrů,
směrodatných odchylek a normalizovaného signálu. Neplatné hodnoty vyvolají konkrétní výjimku.
Ověření: testy normalizace a vstupního kontraktu — 47 testů prošlo; Ruff s limitem 120 znaků.

## Numerické kontroly učení a predikce (2026-11-03)

EEGNet ověřuje tvar a konečnost skóre tříd, skalární konečnou loss před zpětným průchodem,
konečnost gradientů před aktualizací a konečnost parametrů po aktualizaci. Stejné kontroly skóre a loss
platí při validaci. Predikce ověřuje tvar, konečnost, rozsah a součty pravděpodobností i tvar štítků.
Chyba s kontextem epochy/batche zastaví běh; neplatné batchy se nepřeskakují ani neopravují.
Ověření: `.venv/bin/python -m pytest -q --tb=short` — 107 testů prošlo v pracovním stromu včetně opravy
testů továrny. Testy numeriky používají malou skutečnou PyTorch síť a vkládají chyby loss, gradientů a výstupů.

## Oprava testů po merge splitteru (2026-11-03)

Testovací konfigurace a očekávané mapování splitteru používají `general` místo odstraněného backendu `basic`.
Ověření: `tests/unit/test_stage_factory.py` — 30 testů prošlo, celá sada — 107 testů prošlo.
Tato oprava nemění logiku splitteru ani foldové evaluace. Nová a upravená numerická validace i model
prošly kontrolou nejvýše dvou vnořených řídicích struktur a Ruff kontrolou s limitem 120 znaků.


## Aktuální zjednodušení validace na pokyn uživatele (2026-11-03)

Zůstává přímý vstup `FinalTrainingInputDTO` a validace train/val před vytvořením modelu.
Uživatel následně požádal odstranit všechny popsané kontroly závislé na specifikaci signálu a původu.
Byly odstraněny požadavky na `signal_specification` a `epoch_origins`, příslušná schémata i modul
`dataset_separation.py`. Neověřují se již metadata kanálů, jednotek, frekvence, časového okna,
kódování tříd, preprocessingu, původu pokusů, překryvů ani augmentace.

Zůstávají kontroly přítomnosti dat, rozměrů, konečnosti, celočíselných štítků, délky štítků každé nahrávky,
shody počtu kanálů a vzorků, počtu tříd v train proti konfiguraci a neznámých tříd ve val.
Počty tříd se reportují a chybějící známé třídy ve val vyvolají upozornění. Očekávané identity tříd se
neodhadují z metadat; bez explicitní deklarace se porovnává pouze jejich počet a konzistence train/val.
`ValidatedDeepLearningInput` nyní obsahuje `training`, `validation`, `class_counts` a `warnings`.

Kontroly původu nebyly přenesené do jiného kroku. Správné rozdělení dat zůstává úkolem jejich přípravy
a splitteru; validátor netvrdí, že nezávislost sad ověřil. Podrobnosti jsou v `docs/dl-vstupni-validace.md`.
Ověření: `.venv/bin/python -m pytest -q --tb=short` — 74 testů prošlo; Ruff s limitem 120 znaků.
Následující zápisy zachycují předchozí stav; případné požadavky na původ a specifikaci v nich nejsou aktuální.

## Předchozí hranice traineru po merge splitteru (2026-11-03)

Uživatel upřesnil, že hlavní DL trainer test nepotřebuje znát. `FinalTrainingInputDTO` obsahuje
konfiguraci, `training_data` a `validation_data`. `FinalEEGNetTrainer.run()` volá přímo
`validate_dl_input(input_dto)` před seedem a konstrukcí modelu. Dočasný `DLInputDTO`, metoda
`_to_dl_input()` a pomocné funkce adaptéru byly odstraněny. Trainer již nikde nečte foldy;
metadata zdroje uvádějí `training_data` a neobsahují počet foldů.

`ValidatedDeepLearningInput` obsahuje pouze ověřené `training`, `validation`, společný popis signálu,
počty tříd a upozornění. Kontroly rozměrů, hodnot, tříd, původu, oddělení a fitu preprocessingu
zůstávají pro train/val zachované. Test se do traineru ani validátoru nepředává; mergnutá pipeline
ho posílá přímo do `StandardEvaluator` po trénování. Kontrola původu testu vůči ostatním sadám
musí být mimo trainer a tímto krokem nebyla doplněna.

Chybějící `signal_specification` a `epoch_origins` v reálném výstupu splitteru/augmentace zůstávají
samostatným integračním úkolem. Testy hranice traineru pracují se syntetickými daty s těmito metadaty.
Souvisejících 50 testů prošlo. Následně byly na pokyn uživatele opravené dvě zastaralé hodnoty
`basic` na `general` v testech továrny; `.venv/bin/python -m pytest -q --tb=short` — všech 90 testů prošlo.

Následující implementační zápisy zachycují dřívější stav a jsou nahrazené aktuální hranicí výše.

## Implementovaná vstupní validace (2026-11-03)

Navazující zadání implementuje `validate_dl_input()` hned po interním adaptéru v `FinalEEGNetTrainer.run()`,
před seedem, konstrukcí modelu a učením. Kontroly jsou rozdělené do malých pojmenovaných funkcí.
Pydantic schémata ověřují každou nahrávku a její metadata, další funkce kontrolují společnou specifikaci,
třídy, konzistenci původu, oddělení sad podle protokolu, časové překryvy a deklarované fitování preprocessingu.
Trainer používá vrácená ověřená pole; vypisuje počty tříd a upozornění.

Po upřesnění čitelnosti zůstávají jednoduché cykly a podmínky přímo ve validátoru.
Odstraněné jsou helpery, které pouze obalovaly jednoduché průchody sadami; samostatné kontroly
si vlastní funkce zachovávají. Limit znamená dvě vnořené řídicí struktury (`for → if`, `for → for`),
bez započítání základního odsazení těla funkce. Upřesnění je závazně zapsané v `AGENTS.md`.
Stejná úprava je provedená v celé dosud nepushnuté validaci a v upravené části traineru:
obecné `require_condition()` nahradily přímé podmínky a výjimky, jednoduché průchody jsou viditelné
na místě. NumPy operace a samostatné metodické kontroly si pojmenované helpery zachovávají.
Po této úpravě znovu prošlo všech 96 testů a Ruff s limitem 120 znaků.

Přesný kontrakt a meze popisuje [vstupní validace DL](dl-vstupni-validace.md).
Metadata používají plné názvy `signal_specification` a `epoch_origins`.
Současný splitter a augmentace tento kontrakt ještě nepřenášejí; neúplné vstupy nyní hlavní DL odmítá.
Chybějící metadata se neodhadují a nezávislost sad se nepovažuje za ověřenou bez jejich původu.
Nová validace nemění foldové trénování, ostatní modely ani stávající finální evaluaci na val.
Oddělené testovací vyhodnocení zůstává otevřeným úkolem.

Ověření: `.venv/bin/python -m pytest -q` — 96 testů prošlo; navíc Ruff kontrola upravených Python souborů
a kontrola nejvýše dvou úrovní řídicího odsazení v produkčních funkcích. Testy ověřují i chyby metadat,
překryvy a skutečný MNE vstup, nikoli kvalitu modelu na reálných EEG datech.

## Implementovaný dílčí krok (2026-11-03)

Na následné výslovné zadání uživatele je dočasný převod umístěný přímo v `FinalEEGNetTrainer._to_dl_input` a volaný na začátku `run()`. Pipeline a její veřejný `FinalTrainingInputDTO` se nemění. Toto zadání nahrazuje původní návrh umístit přebalovací adaptér mimo trainer.

- Přidán interní `DLInputDTO` s konfigurací EEGNetu a sadami `train`, `val`, `test` typu `EpochPreprocessedDTO`. Jde o první obal sad, nikoli dokončený kontrakt polí, schématu a původu úseků.
- Převod vyžaduje právě jeden fold a tři neprázdné sady včetně epoch. Přebaluje `fold.train_data`, společnou `validation_data` a `fold.test_data`; více foldů odmítá, nic neslučuje ani nově nedělí. Je určený pro BasicSplitter; samotný počet foldů nedokazuje původ ani nezávislost sad.
- Hlavní EEGNet trainer používá train a val z interního DTO. Původní nerozdělené `FinalTrainingInputDTO.training_data` ignoruje. Ostatní modely ani foldové trénování se nemění.
- Test je zatím pouze součástí interního vstupu. Oddělená závěrečná testovací evaluace, úplný vstupní validátor a kontroly překryvu nejsou tímto krokem implementovány. Stávající evaluace pipeline se nemění.
- Ověření: `.venv/bin/python -m pytest tests/unit/test_final_eegnet_input.py tests/unit/test_stage_factory.py -q` — 42 testů prošlo. Ověřeno odmítnutí nesprávného počtu foldů a chybějících/prázdných sad i předání fold train a společné val do trénovací smyčky místo původních dat. Trénovací smyčka je v tomto ověření nahrazena mockem; nejde o trénink na skutečných EEG datech.

## Uživatelský požadavek

Celý postup používá tři explicitní sady **train, val a test**. Po upřesnění výše trainer přijímá pouze train/val; test patří závěrečnému evaluatoru. Trainer nemá přijímat foldy ani si uvnitř rozdělovat data. Val jsou data, na kterých se model validuje po jednotlivých trénovacích epochách. Uživatel chce začít pracovat na DL, ale současný splitter dodává jiný kontrakt: foldy.

Cílem je metodicky správné učení, důvěryhodné vyhodnocení a model, který lze uložit, načíst a použít se stejným významem vstupů i výstupů. Předchozí diskuse se soustředila zejména na chyby před DL, které ovlivňují jeho vstupy a výsledky.

Požadavek train/val/test a význam val jsou výslovné rozhodnutí uživatele. Konkrétní názvy DTO, rozložení modulů, metrika výběru a další podrobnosti níže jsou návrh k realizaci podle následného zadání. Tento dokument není důkaz, že jsou již implementované.

## Současný nesoulad v kódu

Při původním zápisu kontextu platilo (historický stav před merge a úpravou vstupu):

- `src/types/dto/model/training_input_dto.py`: `TrainingInputDTO` obsahuje `folds` a je sdílený mezi EEGNet a sklearn modely.
- `src/types/dto/model/final_training_input_dto.py`: `FinalTrainingInputDTO` také obsahuje foldy vedle `training_data` a volitelných `validation_data`.
- `src/impl/model/deep_learning/eegnet/trainer/eegnet_model_trainer.py`: `train_fold` předává `fold.test_data` do trénovací smyčky jako validační data.
- `src/pipeline/training/training_pipeline.py`: nejprve trénuje foldy, potom předává final traineru původní `epoch_preprocessing_result.data`, tedy data před splitem a před epochovou augmentací. Po dílčím kroku výše hlavní EEGNet trainer tuto položku ignoruje a používá train z jediného foldu; pipeline ji nadále předává kvůli stávajícímu rozhraní.
- `src/impl/model/util/extract/extract_learning_data.py`: spojuje nahrávky do polí `x` a `y`; kontroluje celkové délky a tři rozměry `x`. To nenahrazuje úplnou kontrolu vstupního kontraktu.
- `src/types/dto/model/learning_dataset.py`: současný `LearningDataset` obsahuje pouze `x` a `y`.

Před implementací znovu ověř tyto body v aktuálním kódu. Změna DL nesmí bezdůvodně rozbít cestu pro sklearn nebo jiné uživatele foldů.

## Navržené rozhraní

```text
FinalTrainingInputDTO
  training_data: EpochPreprocessedDTO
  validation_data: EpochPreprocessedDTO
  config: konfigurace modelu a trénování

ValidatedDeepLearningInput
  training: LearningDataset
  validation: LearningDataset
  signal_specification: popis signálu a tříd
  class_counts: počty příkladů tříd
  warnings: upozornění

Závěrečný evaluator
  trained_model: vybraný model
  test_data: EpochPreprocessedDTO

Dataset
  X: numerické pole [N, C, T]
  y: štítky [N]
  provenance: identita a původ každého úseku
```

`N` je počet EEG úseků, `C` počet kanálů, `T` počet časových vzorků. Každá sada může mít jiný počet úseků. Kanály, jejich pořadí a časový rozměr musí odpovídat jednomu vstupnímu schématu. Pro predikci je tedy počet úseků proměnlivý, nikoli pevně svázaný s počtem při trénování.

Popis vstupu musí určovat názvy a pořadí kanálů, vzorkovací frekvenci, jednotky či typ reprezentace, časové okno vůči události, význam tříd a identitu/verzi předzpracování. Původ úseků má umožnit dohledat člověka, měření, původní pokus a vazbu augmentované kopie na originál. Konkrétní datové typy a místo uložení těchto informací je potřeba navrhnout.

Hlavní DL trainer včetně svého vstupního validátoru přijímá jen train a val; test dostane až závěrečný evaluator. Tím se omezuje možnost použít test omylem během výběru modelu.

## Rozdělení odpovědností

| Část | Odpovědnost |
| --- | --- |
| Příprava dat a splitter | Vytvořit tři sady podle domluveného protokolu, zachovat štítky, popis signálu a původ dat. |
| Augmentace | Upravovat pouze train a zachovat vazbu kopií na originály. |
| Případný integrační převod | Mimo DL převést existující výstup na nový kontrakt, pouze pokud je význam všech tří sad jednoznačný. |
| Vstupní validátor DL | Ověřit kontrakt a odmítnout chybný nebo neúplný vstup. |
| Trainer | Učit na train, validovat po epochách na val, obnovit vybraný nejlepší stav. |
| Evaluator | Vyhodnotit vybraný model na test bez dalšího učení či výběru nastavení. |
| Export a loader | Uchovat a ověřit model i informace nutné pro shodné použití. |

Z foldu obsahujícího jen train a test nelze přejmenováním získat tři nezávislé sady. Převod nesmí potichu vybrat první fold, slít překrývající se foldy nebo použít stejná data jako val i test. Pokud třetí sada chybí, musí být explicitně stanoven postup jejího vytvoření mimo DL.

## Kontroly před trénováním

- Všechny tři sady jsou pro tento trénovací protokol přítomné a neprázdné.
- `X` má tvar `[N, C, T]`, `y` má tvar `[N]`; při spojování nahrávek se délky kontrolují i pro každou nahrávku zvlášť.
- Data jsou numerická, konečná a po převodu na podporovaný typ zůstávají konečná. Konfigurace sítě podporuje dané `C` a `T`.
- Skutečné údaje všech sad odpovídají vstupnímu schématu. Pouhé připojení společného popisu nesmí zakrýt rozdíly mezi zdroji.
- Mapování tříd má všude stejný význam; train obsahuje očekávané třídy, val a test neobsahují neznámé štítky. Zastoupení tříd se reportuje.
- Sady dodržují pravidla oddělení původních pokusů a případně osob, měření nebo času. Různá ID kopií nesmějí zakrýt stejný původní pokus.
- Podezřelá amplituda, konstantní kanály a další známky špatného signálu se posuzují podle deklarované reprezentace. Univerzální limit pro všechny jednotky není vhodný.

Zásadní porušení kontraktu má zastavit běh s konkrétní chybou. Nevyrábět chybějící štítky, tiše nevyhazovat problematické úseky a nepokračovat s NaN. Validátor nemůže dokázat správnost ručně chybně označené události; za její význam odpovídá zdroj a příprava dat.

## Metodika a průběh trénování

1. Ověřit vstupy a zaznamenat konfiguraci, identitu dat, rozdělení, seed a prostředí.
2. Vytvořit nový model a jednotné mapování tříd.
3. Provést trénovací epochu na train.
4. Vyhodnotit val v eval režimu, bez gradientů a bez aktualizace trénovacího stavu.
5. Podle předem zvolené metriky uložit nejlepší stav; případně použít předčasné zastavení.
6. Obnovit nejlepší stav podle val.
7. Závěrečně vyhodnotit tento stav na test.
8. Exportovat a ověřit právě tento model.

Test nesmí ovlivňovat výběr epochy, hyperparametrů, rozhodovacích prahů ani seedů. Opakované ladění podle testu ruší jeho roli nezávislé závěrečné zkoušky. Po testu model automaticky nepřetrénovávat na všech datech; tím by vznikl jiný, tímto testem neověřený model.

Split musí odpovídat zamýšlenému použití: noví lidé, nová měření stejného člověka nebo budoucí čas. Náhodné rozdělení úseků samo o sobě nedokazuje zobecnění na nové lidi. Překrývající se okna a kopie jednoho pokusu musí respektovat hranice sad.

Parametry předzpracování učené ze souboru dat se standardně odhadují pouze na train a aplikují na další sady. Případná adaptace na nové měření musí být výslovně součástí protokolu a odpovídat produkčnímu použití. Ne každá pevná filtrace automaticky představuje únik informací; rozhoduje konkrétní operace a dostupnost dat při použití.

## Výstup a serializace

Výstupem je vybraný model, nejlepší epocha a metrika, historie train/val, testovací report, identifikace běhu a jednoznačný stav dokončení. Report má obsahovat počty příkladů a výsledky podle tříd; přijatelné metriky a minimální výkon je nutné určit podle účelu. Dokončený trénink sám neznamená schválení k nasazení.

Predikce pro `N` úseků mají vracet štítky `[N]` a pravděpodobnosti `[N, K]` s jednoznačným pořadím `K` tříd. Ověřovat konečnost, rozsah pravděpodobností a součet každého řádku v toleranci.

Balíček pro nasazení má obsahovat váhy, architekturu a její konfiguraci, mapování tříd, vstupní schéma, popis i naučený stav preprocessingu, verzi formátu a informace o kompatibilitě. Preprocessing může být samostatný artefakt, ale musí být jednoznačně navázaný na model.

Checkpoint pro pokračování trénování je jiný účel: potřebuje navíc konzistentní stav optimizeru, případného scheduleru, náhodných generátorů a průběhu trénování. Nemíchat nejlepší váhy jedné epochy se stavem optimizeru z jiné epochy a netvrdit, že jde o přesné pokračování.

Ukládat nejprve do dočasného umístění, ověřit úplnost balíčku a načtení v novém procesu, porovnat predikce před a po uložení v toleranci a teprve potom označit výsledek za dokončený. Přerušené ukládání ani neplatné váhy nesmějí vytvořit zdánlivě úspěšný výsledek. Zařízení a limity prostředků musí být explicitní; chyba musí být rozpoznatelná i návratovým stavem procesu.

## Doporučené pořadí implementace

- [x] Definovat interní DTO, popis signálu a původ úseků; vymezit hranici DL bez změny kontraktu ostatních modelů.
- [x] Implementovat vstupní kontroly a malé syntetické train/val/test fixture. Kontrakt metadat a meze jsou popsané výše.
- [ ] Napojit jeden trainer na train/val, vybrat a obnovit nejlepší stav, přidat oddělenou testovací evaluaci.
- [ ] Domluvit se splitterem sémantiku a vytvoření tří sad. Případný převod realizovat mimo DL s explicitními pravidly, nikoli jako odhad uvnitř traineru.
- [ ] Upravit DL větev pipeline: odstranit závislost na foldech a automatické finální trénování na nerozdělených datech. Zachovat ostatní cesty projektu.
- [ ] Vyřešit správné předání train augmentace a konzistenci preprocessingu, kanálů, jednotek, časových oken a štítků.
- [ ] Dokončit výstupní kontrakt, export, loader a ověření po načtení.
- [x] Ověřit shodu predikcí před uložením a po načtení EEGNetu na celé val sadě uvnitř serializeru.
- [ ] Provést integrační ověření na skutečných datech a vyhodnotit vhodnost k nasazení podle předem určených kritérií.

## Co musí prokázat ověření

- Chybné rozměry, štítky, neplatná čísla a nesoulad schématu se odmítnou ještě před trénováním.
- Překryv původních pokusů mezi sadami je odhalen podle jejich původu.
- Změna testovacích dat neovlivní trénování ani výběr nejlepší epochy.
- Validace neaktualizuje váhy ani trénovací stav; val se kontroluje po každé trénovací epoše.
- Test i export používají obnovený nejlepší stav, nikoli poslední epochu nebo jiný přetrénovaný model.
- Augmentace nezasahuje val/test; správná train data skutečně dorazí do traineru.
- Predikce mají správný tvar a význam tříd, také po serializaci a načtení v novém procesu.
- Nekompatibilní či poškozený checkpoint a selhání trénování či ukládání nevedou k hlášení úspěchu.
- Existující relevantní testy ostatních cest zůstávají funkční. Úspěch na syntetických datech ověřuje implementaci, nikoli kvalitu EEG klasifikace.

## Podklady z předchozího rozboru

- `reviews/deep-learning-2026-10-20/rozbor.md`: rozbor DL včetně serializace a diagnostických skriptů ve stejném adresáři.
- `reviews/upstream-2026-10-29/rozbor.md`: předchozí kroky a jejich vliv na DL, včetně sond a výstupů.

Pro tento úkol mají přednost zejména nálezy o nejednotném mapování událostí na štítky, časovém posunu při raw augmentaci, intenzitě šumu vůči jednotkám EEG, úniku dat mezi sadami a předání nerozdělených dat final traineru. Jejich platnost a konkrétní podmínky je potřeba ověřit před opravou. Chyba pouze v metadatech exportu nemusí měnit pole, které dostává DL v aktuálním běhu; neoznačovat automaticky každý upstream nález za přímé poškození učení.

## Rozhodnutí, která zbývá konkretizovat

- Pro jaké použití se dělí data: noví lidé, nová měření nebo budoucí čas?
- Kdo a jak dodá tři sady ze současného výstupu splitteru?
- Jaký bude přesný typ metadat a identifikátorů původu?
- Podle které val metriky se vybírá model a jak funguje předčasné zastavení?
- Jaká jsou kritéria přijatelného výkonu, podporovaná zařízení a požadavek na pokračování přerušeného tréninku?

Tyto otázky neblokují vytvoření cílového kontraktu, validátoru a syntetických fixture. Je potřeba je uzavřít před závislou integrací nebo tvrzením, že model splňuje podmínky nasazení.

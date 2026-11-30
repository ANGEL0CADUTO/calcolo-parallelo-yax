# Y = AX: matrice densa per multivettore con MPI e OpenMP

Progetto di fine corso di Sistemi di Calcolo Parallelo e Applicazioni, Università di Roma Tor Vergata, a.a. 2025/2026.
Angelo Romano, matricola 0365634.

Il programma calcola Y ← AX, con A densa M×N e X, Y multivettori di k colonne, in doppia precisione.
A è distribuita a blocchi su una griglia bidimensionale Pr×Pc di processi MPI. A ogni prodotto X viene
diffuso lungo le colonne della griglia, ogni processo moltiplica il suo blocco con OpenMP e le parti di Y
vengono sommate lungo le righe sulla colonna 0. Una variante con kernel CUDA è studiata a parte.
M, N, k e la griglia si scelgono all'avvio. Il risultato viene verificato a ogni esecuzione.

La relazione è [`relazione/relazione.pdf`](relazione/relazione.pdf) e la presentazione
[`relazione/presentazione/presentazione.pdf`](relazione/presentazione/presentazione.pdf),
anche in PowerPoint: [`relazione/presentazione/presentazione.pptx`](relazione/presentazione/presentazione.pptx).

## Compilazione

Servono un compilatore C11 con OpenMP, MPI e, per la GPU, CUDA. Gli script richiedono Python 3.9 o
successivo, senza librerie esterne. Solo per i grafici serve matplotlib.

Sul server di dipartimento, con i moduli `gnu/14.3.0`, `openmpi/5.0.9` e `cuda/13.0`:

```bash
make -j2 all unit machine_bench          # programmi CPU e test unitari
make -j2 CUDA=1 all unit gpu_bench       # anche i kernel GPU
make BLAS=openblas all                   # anche dgemm di OpenBLAS come termine di confronto
```

## Esecuzione

```bash
./serial M N k ripetizioni                         # seriale minimale
./mpi2d_omp M N k ripetizioni [Pr Pc]              # prodotto distribuito
./kernel_bench M N k ripetizioni                   # solo il kernel locale, senza MPI
./dist_vs_serial M N k ripetizioni Pr Pc           # confronto diretto con il seriale
```

Esempi sul nodo da 20 core:

```bash
export OMP_PLACES=cores OMP_PROC_BIND=close
OMP_NUM_THREADS=20 mpirun -np 1 --bind-to none ./mpi2d_omp 8192 8192 32 100
OMP_NUM_THREADS=1 mpirun -np 20 --bind-to core ./mpi2d_omp 8192 8192 32 100        # griglia del modello
OMP_NUM_THREADS=1 mpirun -np 20 --bind-to core ./mpi2d_omp 8192 8192 32 100 4 5    # griglia indicata
```

Senza griglia il programma sceglie la fattorizzazione Pr×Pc che sposta meno dati,
k·[N(Pr−1) + M(Pc−1)] elementi per prodotto. Senza altre indicazioni sceglie da solo anche kernel e blocchi.
Ogni esecuzione stampa una riga con tempo medio, GFLOPS (2MNk/T), esito della validazione e la
configurazione effettivamente usata.

Il tempo misurato comprende broadcast di X, prodotto locale e riduzione di Y a ogni invocazione.
Restano fuori la generazione dei dati, la preparazione di A e la validazione. Per la GPU il tempo delle copie
di X e Y è misurato e riportato a parte.

### Variabili d'ambiente

| Variabile | Valori | Effetto |
|---|---|---|
| `CP_DATA` | `legacy`, `random`, `zero`, `cancellation` | famiglia di dati, generati dagli indici globali |
| `CP_SEED` | intero a 64 bit | seme dei dati pseudocasuali |
| `CP_KERNEL` | `auto`, `k1`, `k1f`, `k2m`, `k2f`, `k3m`, `k3f`, `g1`, `g2`, `g3`, … | kernel locale; `auto` è la regola misurata |
| `CP_JBLOCK` | `off`, `auto`, numero di colonne | blocchi di colonne di A per la cache L2 (K2 e K3) |
| `CP_K2_ROWS` | 1–6 | righe per blocco di registri di K2 |
| `CP_ALLOC` | `legacy`, `a64`, `a2m` | allineamento dei buffer |
| `CP_INIT` | `main`, `parallel` | chi scrive A per primo: decide su quale nodo NUMA finiscono le pagine |
| `CP_REDUCE` | `auto`, `always` | con `always` usa `MPI_Reduce` anche quando la riga della griglia ha un solo processo |
| `CP_PHASE_TIMING` | `off`, `phases`, `phases_sync` | tempi separati di Bcast, kernel e Reduce |
| `CP_GPU_BLOCK`, `CP_GPU_PAD` | interi | thread per blocco e righe vuote di A sulla scheda (studio) |

Un valore non valido ferma il programma con un messaggio.

## Correttezza

```bash
make unit                       # test unitari dei kernel e del nucleo
python3 scripts/check.py        # suite: tutte le varianti, griglie, k, dati, contro il seriale
python3 scripts/check.py --cuda # anche i kernel GPU (build con CUDA=1)
```

Ogni risultato viene confrontato con un riferimento in `long double`. La tolleranza è proporzionale alla
somma dei moduli dei prodotti (`src/common.h`). L'esito `PASS_FULL` indica che sono stati controllati tutti
gli elementi; `PASS_SAMPLED`, usato per i casi grandi, ne controlla un campione e verifica che tutto l'output
sia finito.

## Misure

```bash
python3 scripts/bench.py --preset NOME            # mostra il piano
python3 scripts/bench.py --preset NOME --run      # esegue
```

`bench.py` calibra le ripetizioni, alterna i campioni da processi diversi e salva log, manifesto (comandi,
ambiente, hash dei sorgenti) e riepilogo in CSV.

## Dati e grafici

- `dati/misure.csv`: ogni campione delle campagne finali, con GFLOPS e, dove misurati, i tempi per fase.
- `dati/limiti.csv`: banda e picco misurati di CPU e GPU.
- `dati/taglie_e_debole.csv`: la tabella finale delle taglie e della scalabilità debole.

```bash
python3 dati/grafici.py     # rigenera relazione/figures/*.pdf
```

## Risultati principali

Server di dipartimento: 2 Xeon Silver 4210, 20 core, 71 GB/s in lettura e 729 GFLOPS di picco FP64 misurati.
Con un processo da 20 thread e matrici da 6000 righe o colonne in su:

| k | 3 | 6 | 8 | 20 | 32 |
|---|---|---|---|---|---|
| GFLOPS | 52–56 | 103–109 | 137–146 | 315–332 | 399–414 |
| % del limite di memoria | 98–105 | 97–103 | 97–103 | 89–93 | 70–73 |

## Struttura

```
src/        nucleo: dati e validazione (common), distribuzione 2D (dist2d), kernel CPU e GPU, programmi
tests/      test unitari in C e confronto con il seriale
scripts/    suite di correttezza (check.py) e strumento di misura (bench.py)
dati/       misure finali e script dei grafici
relazione/  relazione (sorgenti LaTeX e PDF) e presentazione (PowerPoint e PDF)
```

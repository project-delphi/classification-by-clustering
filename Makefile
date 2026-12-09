# Classification & regression by stacked clustering: one-command reproduction.
# Every target is idempotent; `make all` resumes where an interrupted run stopped.

UV      ?= uv
CONFIG  ?= configs/full.yaml
PORT    ?= 8000
export PYTHONHASHSEED := 0
export CBC_DATA_HOME  ?= $(CURDIR)/data

.PHONY: help env data smoke experiments report journal paper site serve publish verify test lint all clean-smoke clean-results

help:            ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

env:             ## create the pinned Python environment (uv.lock)
	$(UV) sync --frozen

data: env        ## download, cache and fingerprint all datasets
	$(UV) run cbc data --config $(CONFIG)

smoke: env       ## ~3 min end-to-end check on tiny subsamples (writes results_smoke/)
	$(UV) run cbc run --config configs/smoke.yaml
	$(UV) run cbc report --config configs/smoke.yaml

experiments: data ## run every experiment in the config (resumable, parallel)
	$(UV) run cbc run --config $(CONFIG)

report: env      ## aggregate results -> figures, tables, _variables.yml, site data
	$(UV) run cbc report --config $(CONFIG)

journal:         ## build the public journal-format PDF (submission/journal.qmd) into paper/, where the site links it
	cd submission && quarto render journal.qmd
	cp submission/stacked-clustering-journal.pdf paper/

paper: journal   ## render the Quarto site into _site/: microsite, paper (HTML, two-column PDF), guide, journal PDF
	quarto render

site: paper      ## alias for `paper` (one Quarto project builds both)

serve:           ## live preview of the Quarto site at http://localhost:$(PORT)
	@test -f paper/stacked-clustering-journal.pdf || $(MAKE) journal || echo "journal PDF not built (needs LaTeX): its links will 404 in the preview"
	quarto preview --port $(PORT) --no-browser

publish: paper   ## push _site/ to the gh-pages branch (GitHub Pages)
	quarto publish gh-pages --no-render --no-prompt --no-browser

verify: env      ## compare results/summary.json with configs/reference_summary.json
	$(UV) run cbc verify --config $(CONFIG)

test: env        ## unit tests
	$(UV) run pytest -q

lint: env
	$(UV) run ruff check src tests

all: experiments report paper verify ## everything, in order

clean-smoke:
	rm -rf results_smoke

clean-results:   ## DANGER: delete all experiment results (hours to regenerate)
	@echo "This deletes results/raw. Type 'yes' to continue:"; read ans; [ "$$ans" = yes ] && rm -rf results/raw results/arrays

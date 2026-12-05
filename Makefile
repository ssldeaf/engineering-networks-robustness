LATEX ?= tectonic
PYTHON ?= python

.PHONY: all article example dist clean

all: article

article:
	$(PYTHON) tools/prepare_article.py
	mkdir -p build
	$(LATEX) -o build article.tex

example:
	mkdir -p example/build
	cd example && $(LATEX) -o build example.tex

# Follow the article's inputs and figures; research data are not required.
dist:
	$(PYTHON) tools/prepare_article.py --output dist/misis-article.zip

clean:
	rm -rf build example/build dist
	rm -f *.aux *.log *.out *.toc *.bbl *.blg *.bcf *.run.xml *.xdv *.synctex.gz *.fls *.fdb_latexmk
	rm -f example/example.pdf

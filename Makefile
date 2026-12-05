LATEX ?= tectonic

.PHONY: all article example dist clean

all: article

article:
	mkdir -p build
	$(LATEX) -o build article.tex

example:
	mkdir -p example/build
	cd example && $(LATEX) -o build example.tex

# Zip for Overleaf: completed article, its figures, class, and docs.
dist:
	python study_v2/package_v2.py --overleaf --output dist/misis-article.zip

clean:
	rm -rf build example/build dist
	rm -f *.aux *.log *.out *.toc *.bbl *.blg *.bcf *.run.xml *.xdv *.synctex.gz *.fls *.fdb_latexmk
	rm -f article.pdf example/example.pdf

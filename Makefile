.PHONY: paper reproduce sources
paper:
	mkdir -p build
	tectonic -o build --keep-logs article.tex
reproduce:
	python code/reproduce.py
sources:
	python tools/prepare_article.py --output reproducibility/ARTICLE_V3_0_OVERLEAF.zip

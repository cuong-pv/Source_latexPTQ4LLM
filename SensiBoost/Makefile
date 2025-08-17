all:    paper

paper: paper.tex
	pdflatex -sync-tex=1 -shell-escape paper
	bibtex paper
	pdflatex -sync-tex=1 -shell-escape paper
	pdflatex -sync-tex=1 -shell-escape paper

clean:
	rm -f *.aux *.log *.xml *.out paper.pdf *.bcf *.toc *.blg *.bbl *.dvi *.fls *.tgz
	rm -fr _minted-paper/ tmp/

arxiv:
	tar -czvf preprint.tgz \
		Makefile \
		PRIMEarxiv.sty \
		paper.tex \
		paper.bbl \
		figs/Llama-2-7b-outlier-1_self_attn_o_proj.jpg \
		figs/Llama-2-7b-outlier-31_self_attn_o_proj.jpg \
		figs/circos-Llama-3-8B-4.25.pdf \
		figs/circos-sb22-Llama-3-8B-4.25.pdf \
		figs/lpnorm-07.pdf \
		figs/lpnorm-squred.pdf \
		figs/ppl-decr-mem-inc.pdf \
		figs/ppl-kbab-Llama-2-13B-WikiText2.pdf \
		figs/ppl-kbab-Llama-3-8B-WikiText2.pdf \
		figs/ppl-sbab-Llama-2-13B-WikiText2.pdf \
		figs/ppl-sbab-Llama-3-8B-WikiText2.pdf \
		figs/ppl-sk-Llama-2-13B-WikiText2.pdf \
		figs/sensi-ft-llama.pdf \
		figs/sensi-llama-bit-budget.pdf \
		figs/sensi-qnt-mtd.pdf \
		figs/wtl-llama-comparison.pdf \
		algo-outlier-detection.tex \
		figure-llama2-7b-outliers-3d.tex \
		figure-quant-cfg-allot.tex \
		figure-sensi-ds-meth.tex \
		figure-wtl-llama.tex \
		figure-sk-wikitext.tex \
		figure-quant-cfg-sb22.tex \
		figure-ppl-decr-extra-mem.tex \
		figure-sensi-llama.tex \
		figure-sensi-ft-llama.tex \
		table-hqq-bit-budget.tex \
		table-method-eval-matrix.tex \
		appendix.tex

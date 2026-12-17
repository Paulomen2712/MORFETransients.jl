# Publications and citing

MORFETransients.jl was written for a master's thesis, and it extends MORFE.jl and the direct parametrisation of invariant
manifolds. If the package shows up in your work, please cite the thesis, and MORFE.jl with the method papers below.

## The thesis

P. M. F. d. S. Saraiva, "Parametrisation Method for Reduced Order Modelling Nonlinear Multiphysical Systems with
Transient and Stochastic Excitations", Master's thesis, Technische Universität München, 2026.

The method is its Chapters 3 and 4, the implementation of this package Chapter 5, the reduction examples Chapter 6 and the
identification Chapters 7 and 8. Every page of this site names the thesis's section it follows.

```bibtex
@mastersthesis{saraiva2026,
  author = {Saraiva, Paulo Manuel Ferreira dos Santos},
  title  = {Parametrisation Method for Reduced Order Modelling Nonlinear Multiphysical Systems with Transient and Stochastic Excitations},
  school = {Technische Universit{\"a}t M{\"u}nchen},
  type   = {Master's thesis},
  year   = {2026}
}
```

The repository's `CITATION.cff` gives the same reference for GitHub's "Cite this repository".

```@raw html
<!-- source: author and title: thesis/front/Thesis_FrontCover.tex l. 10, 12; school: same file l. 2 (Technische Universität
     München); degree: "Thesis to obtain the Master of Science Degree in" (thesis/preamble/Thesis_Preamble.tex l. 46) "Robotics,
     Cognition, Intelligence" (Thesis_FrontCover.tex l. 16); year: the cover prints the month and year of the build (December
     2026 for the builds of 14 Dec, thesis/Thesis_2026-12-14_*.pdf) and candidate_1214/CITATION.cff says 2026. The key saraiva2026
     is new (refs.bib has no entry for the thesis). Chapters: candidate_1214_notes/THESIS_SECTIONS.md. -->
```

## MORFE.jl

The package builds on MORFE.jl: it follows MORFE.jl for the full model, its matrices with multilinear terms and finite elements, and
for the solve of one cohomological equation, with its left modes and its invariance error. New are the loads, the kept slaves, the
convolutions and the online integration (thesis, Section 5.1). MORFE.jl's own website lists its papers: [morfeproject.github.io/MORFE.jl](https://morfeproject.github.io/MORFE.jl/).

```bibtex
@inproceedings{martins2026morfe,
  author    = {Martins, Tiago S. and Tuschner, Florian and Vizzaccaro, Alessandra and Trainotti, Francesco and R\"omer, Ulrich J.},
  title     = {{MORFE.jl}: An Open-Source {Julia} Package for High-Order Direct Parametrisation of Invariant Manifolds in Finite Element Multiphysics},
  booktitle = {Fifth International Nonlinear Dynamics Conference ({NODYCON} 2026)},
  address   = {Rome, Italy},
  month     = sep,
  year      = {2026}
}
```

## The direct parametrisation of invariant manifolds

The papers of the method that the package extends to loads given as histories: the direct parametrisation of finite element
structures, its high orders, and its forced and parametrically excited systems.

- A. Vizzaccaro, Y. Shen, L. Salles, J. Blahoš, C. Touzé, Direct computation of nonlinear mapping via normal form for
  reduced-order models of finite element nonlinear structures, *Computer Methods in Applied Mechanics and Engineering* 384,
  113957, 2021. [doi:10.1016/j.cma.2021.113957](https://doi.org/10.1016/j.cma.2021.113957)
- A. Vizzaccaro, A. Opreni, L. Salles, A. Frangi, C. Touzé, High order direct parametrisation of invariant manifolds for model
  order reduction of finite element structures: application to large amplitude vibrations and uncovering of a folding point,
  *Nonlinear Dynamics* 110(1), 525–571, 2022. [doi:10.1007/s11071-022-07651-9](https://doi.org/10.1007/s11071-022-07651-9)
- A. Opreni, A. Vizzaccaro, C. Touzé, A. Frangi, High-order direct parametrisation of invariant manifolds for model order
  reduction of finite element structures: application to generic forcing terms and parametrically excited systems, *Nonlinear
  Dynamics* 111(6), 5401–5447, 2023. [doi:10.1007/s11071-022-07978-3](https://doi.org/10.1007/s11071-022-07978-3)
- A. Vizzaccaro, G. Gobat, A. Frangi, C. Touzé, Direct parametrisation of invariant manifolds for non-autonomous forced systems
  including superharmonic resonances, *Nonlinear Dynamics* 112(8), 6255–6290, 2024.
  [doi:10.1007/s11071-024-09333-0](https://doi.org/10.1007/s11071-024-09333-0)

```bibtex
@article{vizzaccaro2021,
  author  = {Vizzaccaro, A. and Shen, Y. and Salles, L. and Blaho\v{s}, J. and Touz\'e, C.},
  title   = {Direct computation of nonlinear mapping via normal form for reduced-order models of finite element nonlinear structures},
  journal = {Computer Methods in Applied Mechanics and Engineering},
  volume  = {384},
  pages   = {113957},
  year    = {2021},
  doi     = {10.1016/j.cma.2021.113957}
}

@article{vizzaccaro2022,
  author  = {Vizzaccaro, A. and Opreni, A. and Salles, L. and Frangi, A. and Touz\'e, C.},
  title   = {High order direct parametrisation of invariant manifolds for model order reduction of finite element structures: application to large amplitude vibrations and uncovering of a folding point},
  journal = {Nonlinear Dynamics},
  volume  = {110},
  number  = {1},
  pages   = {525--571},
  year    = {2022},
  doi     = {10.1007/s11071-022-07651-9}
}

@article{opreni2023,
  author  = {Opreni, A. and Vizzaccaro, A. and Touz\'e, C. and Frangi, A.},
  title   = {High-order direct parametrisation of invariant manifolds for model order reduction of finite element structures: application to generic forcing terms and parametrically excited systems},
  journal = {Nonlinear Dynamics},
  volume  = {111},
  number  = {6},
  pages   = {5401--5447},
  year    = {2023},
  doi     = {10.1007/s11071-022-07978-3}
}

@article{vizzaccaro2024,
  author  = {Vizzaccaro, A. and Gobat, G. and Frangi, A. and Touz\'e, C.},
  title   = {Direct parametrisation of invariant manifolds for non-autonomous forced systems including superharmonic resonances},
  journal = {Nonlinear Dynamics},
  volume  = {112},
  number  = {8},
  pages   = {6255--6290},
  year    = {2024},
  doi     = {10.1007/s11071-024-09333-0}
}
```

```@raw html
<!-- source: every BibTeX entry above except saraiva2026 is copied unchanged, key included, from thesis/refs.bib
     (martins2026morfe l. 284, vizzaccaro2022 l. 98, opreni2023 l. 109, vizzaccaro2024 l. 240, vizzaccaro2021 l. 1339).
     Selection: the MORFE.jl and direct-parametrisation papers that the thesis's Chapters 1, 3, 4 and 5 cite (martins2026morfe 20
     times, vizzaccaro2022 6, opreni2023 4, vizzaccaro2021 1, vizzaccaro2024 1), restricted to published entries. Left out:
     martins2026morfejournal (@unpublished, "In preparation"), every other @unpublished, @misc and @mastersthesis entry.
     martins2026morfe has no volume or pages: it is the NODYCON 2026 contribution (Rome, September 2026), which MORFE.jl's
     website/publications.html lists as a conference presentation; kept as MORFE.jl's reference, see partC/notes_home.md.
     what the package takes from MORFE.jl and what is new: thesis Section 5.1 "Extension of MORFE.jl", ch05 l. 11-21. -->
```

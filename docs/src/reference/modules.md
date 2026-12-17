# Modules

The package `MORFETransients` and the library `MORFETransientsWords` are each split into modules, one per task. This page
gives every module's own description; the functions are on the task pages. `using MORFETransients` brings in the names the
package exports; a name exported only by its module needs `using MORFETransients.<Module>` or the qualified name. Every
module has a docstring. For the words the code uses against the thesis's, see the
[glossary](glossary.md).

## The package

```@docs
MORFETransients
```

### The full model and its loads

The structural model with its loads multiplying the state, and the histories of the loads as driver increments. Task page:
[Model and loads](model.md).

```@docs
MORFETransients.StochasticModel
MORFETransients.Drivers
```

### The build

The operators of the model, the masters and kept slaves, and the build of the parametrisation and the reduced dynamics in
product form (thesis, Chapters 4 and 5). Task page: [Building the reduced model](build.md).

```@docs
MORFETransients.StochasticParametrisationMethod
```

### The online integration and the invariance residual

The reduced model run along a load history (thesis, Section 5.4), and the invariance residual of a build on the full model.
Task page: [Running the reduced model](run.md).

```@docs
MORFETransients.OnlineIntegration
MORFETransients.Validation
```

### The full model as reference

Task page: [The full model as reference](full_model.md).

```@docs
MORFETransients.FullOrderReference
```

### Statistics

The module `MORFETransients.ResponseStatistics`: its description opens the page [Statistics](statistics.md), which lists
the whole module.

### Identification

The identified model and its identification from records (thesis, Chapter 7). Task page:
[Identification](identification.md).

```@docs
MORFETransients.Identification
```

### The models of the examples

The swimmer of the thesis's identification chapter, as operators of the package. Task page: [Model and loads](model.md).

```@docs
MORFETransients.ExampleModels
```

## The plain-words library

The series in iterated integrals of words, before the time letters are summed into convolutions (thesis, Sections
4.2–4.4). Task page: [The plain-words library](words.md); walkthrough:
[The plain-words library](../tutorials/plain_words.md).

```@docs
MORFETransientsWords
MORFETransientsWords.Words
MORFETransientsWords.StratonovichPolynomials
MORFETransientsWords.WordParametrisationMethod
MORFETransientsWords.WordIntegration
MORFETransientsWords.Evaluation
MORFETransientsWords.WordValidation
MORFETransientsWords.ExperimentControls
```

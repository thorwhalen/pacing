# About this build

This documentation was built on **2026-12-23 16:09 UTC** from commit feae901 on branch main, for **pacing 0.0.10** (from pyproject.toml).

#### NOTE
Nothing suggests a mismatch: the tree was clean at the commit above, and the documented version is the one on PyPI.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | feae9017e05572273a3535855cf5c368a55c3f08 |
| Branch              | main                                     |
| Tags at this commit | 0.0.10                                   |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/pacing     |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/pacing                                                             |
| Run          | 51377298002                                                                   |
| Ref          | refs/heads/main                                                               |
| Event commit | 5f81f6df8b216f30772db90d30c26d2161429caa (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.28  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                                         |
|---------------|-----------------------------------------|
| theme         | auto (Sphinx theme sphinxawesome_theme) |
| accent        | #6f3f8c                                 |
| api_generator | autosummary                             |
| ignore        | tests/, scrap/, examples/               |
| agent_outputs | true                                    |
| aggregates    | md                                      |
| ai_artifacts  | true                                    |

## Package on PyPI

Latest release: 0.0.10, the same as the documented version.

## Reproduce

```bash
git clone https://github.com/thorwhalen/pacing && cd pacing
git checkout feae9017e05572273a3535855cf5c368a55c3f08
pip install "epythet==0.2.28"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).

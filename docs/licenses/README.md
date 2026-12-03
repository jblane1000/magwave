# Vendored licence texts

These texts are vendored verbatim so that the OpenCASCADE Technology licensing obligation is met from
the source tree and from the source distribution. MagWave depends on OCCT through the `cadquery-ocp`
package; it neither bundles nor redistributes OCCT itself (ADR 0006, item 7).

| File | Upstream | Fetched | sha256 |
|---|---|---|---|
| `docs/licenses/occt-LGPL-2.1.txt` | https://raw.githubusercontent.com/Open-Cascade-SAS/OCCT/master/LICENSE_LGPL_21.txt | 2026-12-03 | `e237fa56668030e928551ddd60f05df5fe957f75eab874bbd017e085ed722e7c` |
| `docs/licenses/occt-exception-1.0.txt` | https://raw.githubusercontent.com/Open-Cascade-SAS/OCCT/master/OCCT_LGPL_EXCEPTION.txt | 2026-12-03 | `04580a884ea6cea294402649ff7b5cbb167d47462d1340a4ed33e550db10a81b` |

`occt-LGPL-2.1.txt` is the GNU Lesser General Public License version 2.1, the licence OCCT is
distributed under. `occt-exception-1.0.txt` is the Open CASCADE exception (version 1.0) to that
licence, which lets object code incorporate material from OCCT header files.

Both files are byte-exact copies of the upstream files: do not reformat, rewrap or edit them.
`tests/test_release_paperwork.py` pins both hashes. A hash that differs from the one recorded here
means upstream changed the text, and the pin must be updated deliberately rather than re-baselined.

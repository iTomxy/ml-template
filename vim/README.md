Configurations of [vim](vimrc) and [neovim](_config--nvim/).

# Neovim

Config path:
- linux: `~/.config/nvim/`
- windows: `%LOCALAPPDATA%\nvim\`, see [config-nvim.bat](config-nvim.bat).

Config structure:
```
~/.config/nvim/
|- init.lua
`- lua/
   |- config/
   |  |- lazy.lua
   |  |- options.lua
   |  |- autocmds.lua
   |  |- keymaps.lua
   |  `- run.lua
   `- plugins/
```

Dependencies:
- git
- [ripgrep](https://github.com/burntsushi/ripgrep) (`rg`)
- node, npm
- Nerd Font (for default dir.lua)
  - windows: `winget install --id DEVCOM.JetBrainsMonoNerdFont -e`,
  and change the default font of terminal to "JetBrainsMono Nerd Font"
  (Ctrl + , -> Defaults -> Text -> Font).
- `fd`: for fast file finding (used in snacks explorer)
  - windows: `winget install --id sharkdp.fd -e`

## Opening a folder

Run `nvim <folder>` to use that folder as Neovim's working directory.
`Space e` toggles the explorer and `Space f f` searches for files there.
Use `:pwd` to check the working directory and `:cd <folder>` to change it.
Opening a file or passing multiple paths keeps the terminal's working directory.

## Tree-sitter parsers

Neovim can use bundled and previously installed parsers without a compiler.
To enable automatic parser installs and updates, put a C compiler on `PATH`
or set `CC` to its executable. On Windows, you can install
[WinLibs GCC](https://github.com/brechtsanders/winlibs_mingw) with WinGet.

```powershell
winget install --id BrechtSanders.WinLibs.POSIX.UCRT -e
```

Open a new terminal, check `gcc --version`, then start Neovim.
[treesitter.lua](_config--nvim/lua/plugins/treesitter.lua) will request the
configured parsers, including Python.

## Coding assistance

On a new machine, let lazy.nvim install the plugins, then run this command
in Neovim and restart after Mason finishes.

```vim
:MasonInstall pyright ruff bash-language-server shellcheck shfmt
```

[lsp.lua](_config--nvim/lua/plugins/lsp.lua) configures the language servers,
Blink completion and smart pairing. Blink suggests symbols, paths and words
from open buffers. Snippet suggestions are disabled. Documentation appears
when you select a completion, and parameter hints appear during a function
call when the server supports them.

| Filetype | Coding assistance | F8 or `:FormatFile` |
| --- | --- | --- |
| Python | Pyright for completions and type information, Ruff for linting | Ruff |
| Shell | Bash Language Server with ShellCheck diagnostics | shfmt via Bash Language Server |
| DOS batch | Word and path completion, paired brackets and quotes | Built-in reindent |

F8 formats the whole file on demand and falls back to reindent when no
configured formatter is attached. Saving only applies the cleanup below.

In Insert mode, use `Ctrl-Space` to open completion, `Ctrl-N` and `Ctrl-P`
to move through suggestions, `Ctrl-Y` to accept and `Ctrl-K` to toggle
signature help. In Normal mode, use `K` for hover information and
`:checkhealth vim.lsp` to see which servers are attached.

## Running a file

Press **F9** in Normal, Insert or Visual mode, or use `:RunFile`. Neovim saves
the whole file and runs it in an interactive terminal split with the file's
directory as the working directory. A failed save or compile stops the run.

[keymaps.lua](_config--nvim/lua/config/keymaps.lua) connects F9 to the Lua
function in [run.lua](_config--nvim/lua/config/run.lua). To add a filetype,
return its command and optional compile command from `commands()`. Each argument
is a separate list item so paths with spaces work.

| Filetype | Tools on PATH |
| --- | --- |
| C / C++ | `gcc` / `g++` (temporary executable) |
| Java (single class without a package) | `javac`, then `java` |
| Python | `python` on Windows, `python3` elsewhere |
| MATLAB / Octave | `octave` |
| Shell | `bash` |
| Windows batch | `cmd.exe` |
| PowerShell | `powershell` on Windows, `pwsh` elsewhere |

## Cleaning up on save

[autocmds.lua](_config--nvim/lua/config/autocmds.lua) registers a
`BufWritePre` callback for ordinary text files. It removes trailing spaces
and tabs and drops blank lines at the end, preserving blank lines inside the
file. Neovim's `fixendofline` terminates the last line without adding a blank
line. Project `.editorconfig` settings for `trim_trailing_whitespace` and
`insert_final_newline` take precedence.

# References

1. [告别 VS Code！2026 版 NeoVim 配置全攻略：30分钟打造 AI 编程神器](https://juejin.cn/post/7594028166135529472)
2. [ayamir/nvimdots](https://github.com/ayamir/nvimdots)

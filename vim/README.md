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
- Nerd Font (for icons used in the explorer from Snacks.nvim)
  - windows: `winget install --id DEVCOM.JetBrainsMonoNerdFont -e`,
  and change the default font of terminal to "JetBrainsMono Nerd Font"
  (Ctrl + , -> Defaults -> Text -> Font).
  - vscode connecting to linux:
  Install the font with
    ```shell
    mkdir -p ~/.local/share/fonts
    curl -fL https://github.com/ryanoasis/nerd-fonts/releases/latest/download/JetBrainsMono.tar.xz \
      | tar -xJ -C ~/.local/share/fonts
    fc-cache -f
    ```
    Then config VS Code: Ctrl+, -> terminal.integrated.fontFamily set to `JetBrainsMono Nerd Font`.
- `fd`: for fast file finding (used in snacks explorer)
  - windows: `winget install --id sharkdp.fd -e`
  - linux:
    ```shell
    tmp=$(mktemp -d)
    curl -fL https://github.com/sharkdp/fd/releases/download/v10.5.2/fd-v10.5.2-x86_64-unknown-linux-gnu.tar.gz \
      | tar -xz -C "$tmp"

    # place the binary/executable in ~/.local/bin/
    # or any other path that is in your PATH
    mkdir -p ~/.local/bin
    cp "$tmp"/fd-v10.5.2-x86_64-unknown-linux-gnu/fd ~/.local/bin/fd
    chmod +x ~/.local/bin/fd
    rm -rf "$tmp"
    ```

## Coding assistance

On a new machine, let lazy.nvim install the plugins, then run this command
in Neovim and restart after Mason finishes.

```vim
:MasonInstall pyright ruff bash-language-server shellcheck shfmt
```

[lsp.lua](_config--nvim/lua/plugins/lsp.lua) configures the language servers,
Blink completion and smart pairing.
Blink suggests symbols, paths and words from open buffers.
Snippet suggestions are disabled. Documentation appears when you select a completion,
and parameter hints appear during a function call when the server supports them.

| Filetype | Coding assistance | F8 or `:FormatFile` |
| --- | --- | --- |
| Python | Pyright for completions and type information, Ruff for linting | Ruff |
| Shell | Bash Language Server with ShellCheck diagnostics | shfmt via Bash Language Server |
| DOS batch | Word and path completion, paired brackets and quotes | Built-in reindent |

F8 formats the whole file on demand and falls back to reindent when no configured formatter is attached.
Saving only applies the cleanup below.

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

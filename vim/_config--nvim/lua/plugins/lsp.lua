return {
  {
    "mason-org/mason.nvim",
    opts = {},
  },
  {
    "saghen/blink.cmp",
    version = "1.*",
    opts = {
      sources = { default = { "lsp", "path", "buffer" } },
      completion = {
        documentation = { auto_show = true, auto_show_delay_ms = 300 },
      },
      signature = { enabled = true },
    },
  },
  {
    "windwp/nvim-autopairs",
    event = "InsertEnter",
    opts = {},
  },
  {
    "neovim/nvim-lspconfig",
    dependencies = {
      "mason-org/mason.nvim",
      "saghen/blink.cmp",
    },
    config = function()
      local capabilities = require("blink.cmp").get_lsp_capabilities()
      capabilities.textDocument.completion.completionItem.snippetSupport = false
      vim.lsp.config("*", { capabilities = capabilities })

      vim.lsp.config("lua_ls", {
        settings = {
          Lua = {
            diagnostics = { globals = { "vim" } },
          },
        },
      })

      vim.lsp.config("ruff", {
        on_attach = function(client)
          -- Let Pyright answer hover requests.
          client.server_capabilities.hoverProvider = false
        end,
      })

      if vim.fn.has("win32") == 1 then
        -- Bash LS launches tools through Node, which needs the native executables
        -- behind Mason's .cmd wrappers. The shfmt filename includes its version.
        local packages = require("mason.settings").current.install_root_dir .. "/packages"
        local function executable(name)
          return vim.fn.globpath(packages, name .. "/" .. name .. "*.exe", true, true)[1] or name
        end
        vim.lsp.config("bashls", {
          settings = {
            bashIde = {
              shellcheckPath = executable("shellcheck"),
              shfmt = { path = executable("shfmt") },
            },
          },
        })
      end

      vim.lsp.enable({ "lua_ls", "pyright", "ruff", "bashls" })
    end,
  },
}

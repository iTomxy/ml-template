-- Match nvim-treesitter's compiler choices before lazy.nvim runs the build hook.
local compilers = { "cc", "gcc", "clang", "cl", "zig", vim.env.CC }
local can_compile = vim.iter(compilers):any(function(cc)
  return vim.fn.executable(cc) == 1
end)

return {
  {
    "nvim-treesitter/nvim-treesitter",
    branch = "master", -- compatible with Neovim 0.11.x
    lazy = false,
    build = can_compile and ":TSUpdate" or false,
    config = function()
      require("nvim-treesitter.configs").setup({
        ensure_installed = can_compile and { "lua", "python", "vim", "vimdoc", "query" } or {},
        auto_install = can_compile,
        highlight = { enable = true },
        indent = { enable = true },
      })
    end,
  },
}

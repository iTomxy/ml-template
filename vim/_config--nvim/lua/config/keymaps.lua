local map = vim.keymap.set

-- Use Ruff for Python and shfmt through Bash LS for shell scripts.
local formatters = { python = "ruff", sh = "bashls", bash = "bashls" }
local format_desc = { desc = "Format or reindent the current file" }
vim.api.nvim_create_user_command("FormatFile", function()
  local name = formatters[vim.bo.filetype]
  if name and #vim.lsp.get_clients({ bufnr = 0, name = name, method = "textDocument/formatting" }) > 0 then
    vim.lsp.buf.format({ name = name, timeout_ms = 3000 })
  else
    vim.cmd("normal! gg=G")
  end
end, format_desc)
map("n", "<F8>", "<Cmd>FormatFile<CR>", format_desc)
map({ "i", "x" }, "<F8>", "<Esc><Cmd>FormatFile<CR>", format_desc)

-- Leave Insert or Visual mode before saving the whole file.
local run_desc = { desc = "Save, compile and run the current file" }
vim.api.nvim_create_user_command("RunFile", require("config.run"), run_desc)
map("n", "<F9>", "<Cmd>RunFile<CR>", run_desc)
map({ "i", "x" }, "<F9>", "<Esc><Cmd>RunFile<CR>", run_desc)

-- Move between tab pages.
map("n", "<C-Left>", "gT", { desc = "Previous tab" })
map("i", "<C-Left>", "<Esc>gTa", { desc = "Previous tab" })
map("x", "<C-Left>", "<Esc>gT", { desc = "Previous tab" })
map("n", "<C-Right>", "gt", { desc = "Next tab" })
map("i", "<C-Right>", "<Esc>gta", { desc = "Next tab" })
map("x", "<C-Right>", "<Esc>gt", { desc = "Next tab" })
map("n", "<C-t>", "<Cmd>tabnew<CR>", { desc = "New tab" })

map("n", "<C-a>", "ggVG", { desc = "Select all" })
map("i", "<C-a>", "<Esc>ggVG", { desc = "Select all" })

-- System clipboard
map("x", "<C-Insert>", '"+y', { desc = "Copy to clipboard" })
map({ "n", "x" }, "<S-Insert>", '"+p', { desc = "Paste from clipboard" })
map("i", "<S-Insert>", "<C-r><C-o>+", { desc = "Paste from clipboard" })

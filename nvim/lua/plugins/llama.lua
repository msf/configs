return {
	"ggml-org/llama.vim",
	init = function()
		local port = vim.uv.os_gethostname():match("^[^.]+") == "liskov" and 1090 or 8090
		local endpoint = "http://127.0.0.1:" .. port
		vim.g.llama_config = {
			endpoint_fim = endpoint .. "/infill",
			endpoint_inst = endpoint .. "/v1/chat/completions",
			model_fim = "fim_model",
			model_inst = "inst_model",
		}
	end,
}

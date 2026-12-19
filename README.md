# ask - Local LLM Assistant for Arch Linux                              

A local AI assistant that helps with Arch Linux system administration, code navigation, and         
debugging using Ollama.                                                                             

## Features                                                                                            

 • Interactive REPL mode with command history and tab completion                                    
 • Persistent sessions with memory management                                                       
 • Code navigation using tree-sitter parsers and language servers                                   
 • System information queries with read-only tools                                                  
 • Markdown rendering of responses                                                                  
 • Tool calling for code analysis, system commands, and file operations                             

## Installation                                                                                        

 1 Install required dependencies:                                                                   
                                                                                                    
```
 sudo pacman -S python ollama tree-sitter-python python-rich             
```

This installs:                                                                                      

 • `python` - Base Python interpreter                                                                 
 • `ollama` - Language model server (already installed)                                               
 • `tree-sitter-python` - Python grammar for tree-sitter parsing                                      
 • `python-rich` - Rich text formatting library for TUI
                                                                                                    
```
    ollama pull qwen3-coder:30b                                                                     
```                                                                                                    

## Usage                                                                                               

### Basic usage:                                                                                        
                                                                                                    
```
 # Interactive mode                                                                                 
 ask                                                                                                
                                                                                                    
 # One-shot query                                                                                   
 ask "why is my wifi dropping?"                                                                     
                                                                                                    
 # With persistent session                                                                          
 ask -s wifi "why is my wifi dropping?"                                                             
                                                                                                    
 # Pipe input and continue chatting                                                                 
 journalctl -b -p err | ask -i -s wifi "anything stand out?"                                        
```                                                                                                    

### Commands:                                                                                           

 • /clear - Forget conversation memory                                                              
 • /model [name] - Switch model                                                                     
 • /doctor - Show detected parsers and tools                                                        
 • /help - Show help text                                                                           
 • /exit - Quit                                                                                     

## Tools Available                                                                                     

The assistant can use these read-only system tools:                                                 

 • Code analysis: code_outline, read_symbol, read_variable, read_lines, grep_code, project_tree     
 • Language server integration: lsp for definitions, references, hover information                  
 • System commands: run_readonly for safe system queries (journalctl, pacman, systemctl, etc.)      

## Configuration                                                                                       

Environment variables:                                                                              

 • `OLLAMA_URL` - Ollama API endpoint (default: http://localhost:11434/api/chat)                      
 • `ASK_MODEL` - Default model name (default: qwen3-coder:30b)                                        
 • `ASK_NUM_CTX ` - Context window size (default: 65536)                                               
 • `XDG_STATE_HOME` - State directory (default: ~/.local/state/ask)                                   
 • `ASK_WIDTH` - Maximum width for output (default: 100)                                              

## Examples                                                                                            

                                                                                                    
 ```sh
 # Check system logs                                                                                
 ask "what are the most recent errors in the system log?"                                           
                                                                                                    
 # Debug a Python script                                                                            
 ask "explain what this function does and suggest improvements"                                     
 # Then pipe the code:                                                                              
 cat my_script.py | ask -i "analyze this code"                                                      
                                                                                                    
 # Find configuration files                                                                         
 ask "where is the SSH configuration file located?"                                                 
 ```                                                                              

## Requirements                                                                                        

 • Python 3.8+                                                                                      
 • Ollama server running                                                                            
 • `python-tree-sitter` for enhanced code parsing

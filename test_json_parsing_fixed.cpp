#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>
#include <sstream>

// 修复后的JSON解析逻辑
void ParseJsonResponse(const std::string& json, std::unordered_map<std::string, std::string>* fields) {
    std::cout << "原始JSON: " << json << std::endl;
    
    std::string json_copy = json;
    // 去除首尾大括号
    if (json_copy.size() >= 2 && json_copy[0] == '{' && json_copy[json_copy.size() - 1] == '}') {
        json_copy = json_copy.substr(1, json_copy.size() - 2);
    }
    
    std::cout << "去除大括号后: " << json_copy << std::endl;
    
    // 改进的JSON解析逻辑，正确处理包含逗号的字符串值
    size_t pos = 0;
    while (pos < json_copy.length()) {
        // 跳过空白字符
        while (pos < json_copy.length() && (json_copy[pos] == ' ' || json_copy[pos] == '\t')) {
            pos++;
        }
        if (pos >= json_copy.length()) break;
        
        // 查找键
        if (json_copy[pos] != '"') {
            // 如果不是以引号开头，跳过到下一个逗号
            while (pos < json_copy.length() && json_copy[pos] != ',') {
                pos++;
            }
            if (pos < json_copy.length()) pos++; // 跳过逗号
            continue;
        }
        
        // 提取键（假设键总是被引号包围）
        size_t key_start = pos + 1;
        size_t key_end = json_copy.find('"', key_start);
        if (key_end == std::string::npos) break;
        
        std::string key = json_copy.substr(key_start, key_end - key_start);
        pos = key_end + 1;
        
        // 跳过空白字符和冒号
        while (pos < json_copy.length() && (json_copy[pos] == ' ' || json_copy[pos] == '\t')) {
            pos++;
        }
        if (pos >= json_copy.length() || json_copy[pos] != ':') break;
        pos++; // 跳过冒号
        
        // 跳过空白字符
        while (pos < json_copy.length() && (json_copy[pos] == ' ' || json_copy[pos] == '\t')) {
            pos++;
        }
        if (pos >= json_copy.length()) break;
        
        // 提取值
        std::string value;
        if (json_copy[pos] == '"') {
            // 字符串值
            size_t value_start = pos + 1;
            size_t value_end = value_start;
            
            // 查找字符串结束引号，处理转义字符
            while (value_end < json_copy.length()) {
                if (json_copy[value_end] == '"' && (value_end == value_start || json_copy[value_end - 1] != '\\')) {
                    break;
                }
                value_end++;
            }
            
            if (value_end < json_copy.length()) {
                value = json_copy.substr(value_start, value_end - value_start);
                pos = value_end + 1;
            } else {
                break;
            }
        } else {
            // 非字符串值（数字、布尔值等）
            size_t value_start = pos;
            while (pos < json_copy.length() && json_copy[pos] != ',' && json_copy[pos] != '}') {
                pos++;
            }
            value = json_copy.substr(value_start, pos - value_start);
            
            // 去除尾部空白字符
            while (!value.empty() && (value.back() == ' ' || value.back() == '\t')) {
                value.pop_back();
            }
        }
        
        (*fields)[key] = value;
        std::cout << "解析到 键: '" << key << "' 值: '" << value << "'" << std::endl;
        
        // 跳过逗号
        while (pos < json_copy.length() && (json_copy[pos] == ' ' || json_copy[pos] == '\t')) {
            pos++;
        }
        if (pos < json_copy.length() && json_copy[pos] == ',') {
            pos++;
        }
    }
}

int main() {
    std::unordered_map<std::string, std::string> fields;
    
    // 测试简单的成功响应
    std::cout << "=== 测试简单响应 ===" << std::endl;
    fields.clear();
    ParseJsonResponse("{\"status\": \"success\"}", &fields);
    std::cout << "status字段: '" << fields["status"] << "'" << std::endl;
    std::cout << "status == \"success\": " << (fields["status"] == "success" ? "true" : "false") << std::endl;
    std::cout << std::endl;
    
    // 测试包含allocations的响应
    std::cout << "=== 测试包含allocations的响应 ===" << std::endl;
    fields.clear();
    ParseJsonResponse("{\"status\": \"success\", \"allocations\": \"[9:0.100000,8:0.100000,7:0.100000,6:0.100000,5:0.100000]\"}", &fields);
    std::cout << "status字段: '" << fields["status"] << "'" << std::endl;
    std::cout << "allocations字段: '" << fields["allocations"] << "'" << std::endl;
    std::cout << "status == \"success\": " << (fields["status"] == "success" ? "true" : "false") << std::endl;
    std::cout << std::endl;
    
    return 0;
} 

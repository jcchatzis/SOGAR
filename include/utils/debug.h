#pragma once
#include "base.h"
#include "model/branch.h"
#include <chrono>
#include <iomanip>
#include <sstream>
#include <locale>

#ifndef DEBUG
#define DEBUG false
#endif

#define DEBUG_PRINT false

namespace STreeD {

	/* DEBUG functions */
	inline void PrintIndent(int depth) {
		if (!DEBUG_PRINT) return;
		for (int i = 0; i < depth; i++) std::cout << "  ";
	}

	inline void DebugBranch(const Branch& branch) {
		if (!DEBUG_PRINT) return;
		PrintIndent(branch.Depth());
		std::cout << branch << std::endl;
	}

	inline void DebugBranch(const Branch& branch, int feature) {
		if (!DEBUG_PRINT) return;
		PrintIndent(branch.Depth() + 1);
		std::cout << branch << " > " << feature << std::endl;
	}

	inline bool IsBranch(const Branch& branch, std::vector<int> features) {
		if (branch.Depth() != features.size()) return false;
		for (int i = 0; i < branch.Depth(); i++) {
			if (branch[i] != features[i]) return false;
		}
		return true;
	}

	inline void Pause(const Branch& branch, std::vector<int> features) {
		if (!DEBUG_PRINT) return;
		if (IsBranch(branch, features)) {
			std::cout << "Pause" << std::endl;
		}
	}

	inline void myinfo(const std::string& function_name, const std::string& msg) {
		std::cout << "ℹ️  " << function_name << ": " << msg << std::endl;
	}

	template<typename... Args>
	void myinfo_f(const std::string& function_name, const std::string& format, Args... args) {
		char buffer[1024];
		snprintf(buffer, sizeof(buffer), format.c_str(), convert_for_printf(args)...);
		std::cout << "ℹ️ " << function_name << ": " << buffer << std::endl;
	}

	inline void mydebug(const std::string& function_name, const std::string& msg) {
		// Get current time
		auto now_time_t = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
		auto now_tm = *std::localtime(&now_time_t);
		
		// Format time as HH:MM:SS
		std::ostringstream time_stream;
		time_stream << std::setfill('0') << std::setw(2) << now_tm.tm_hour << ":"
		            << std::setfill('0') << std::setw(2) << now_tm.tm_min << ":"
		            << std::setfill('0') << std::setw(2) << now_tm.tm_sec;
		
		std::cout << "[" << time_stream.str() << "] 🐛 " << function_name << ": " << msg << std::endl;
	}

	// Helper function to format integers with commas
	inline std::string format_with_commas(long long value) {
		std::string num_str = std::to_string(value);
		int insert_position = num_str.length() - 3;
		while (insert_position > 0) {
			num_str.insert(insert_position, ",");
			insert_position -= 3;
		}
		return num_str;
	}

	// Helper to convert std::string to const char* for snprintf
	template<typename T>
	auto convert_for_printf(T&& arg) {
		if constexpr (std::is_same_v<typename std::decay<T>::type, std::string>) {
			return arg.c_str();
		} else {
			return std::forward<T>(arg);
		}
	}

	// Helper function for formatted debug messages
	template<typename... Args>
	void mydebug_f(const std::string& function_name, const std::string& format, Args... args) {
		// Get current time
		auto now_time_t = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
		auto now_tm = *std::localtime(&now_time_t);
		
		// Format time as HH:MM:SS
		std::ostringstream time_stream;
		time_stream << std::setfill('0') << std::setw(2) << now_tm.tm_hour << ":"
		            << std::setfill('0') << std::setw(2) << now_tm.tm_min << ":"
		            << std::setfill('0') << std::setw(2) << now_tm.tm_sec;
		
		char buffer[1024];
		snprintf(buffer, sizeof(buffer), format.c_str(), convert_for_printf(args)...);
		
		// Apply locale formatting for numbers with commas
		std::string msg(buffer);
		std::cout.imbue(std::locale(""));
		std::cout << "[" << time_stream.str() << "] 🐛 " << function_name << ": " << msg << std::endl;
	}

	inline void mywarn(const std::string& function_name, const std::string& msg) {
		std::cout << "⚠️ " << function_name << ": " << msg << std::endl;
	}

	// Helper function for formatted warning messages
	template<typename... Args>
	void mywarn_f(const std::string& function_name, const std::string& format, Args... args) {
		char buffer[1024];
		snprintf(buffer, sizeof(buffer), format.c_str(), convert_for_printf(args)...);
		std::cout << "⚠️ " << function_name << ": " << buffer << std::endl;
	}

	inline void myerror(const std::string& function_name, const std::string& msg) {
		std::cout << "❌ " << function_name << ": " << msg << std::endl;
	}

	// Helper function for formatted error messages
	template<typename... Args>
	void myerror_f(const std::string& function_name, const std::string& format, Args... args) {
		char buffer[1024];
		snprintf(buffer, sizeof(buffer), format.c_str(), convert_for_printf(args)...);
		std::cout << "❌ " << function_name << ": " << buffer << std::endl;
	}

	inline void mysuccess(const std::string& function_name, const std::string& msg) {
		std::cout << "✅ " << function_name << ": " << msg << std::endl;
	}

	// Helper function for formatted success messages
	template<typename... Args>
	void mysucces_f(const std::string& function_name, const std::string& format, Args... args) {
		char buffer[1024];
		snprintf(buffer, sizeof(buffer), format.c_str(), convert_for_printf(args)...);
		std::cout << "✅ " << function_name << ": " << buffer << std::endl;
	}

	// Macro overloading helpers
	#define GET_MACRO(_1, _2, _3, _4, _5, _6, _7, _8, NAME, ...) NAME
	
	// Overloaded DEBUG_MSG - automatically chooses between simple and formatted
	#define DEBUG_MSG_1(msg) STreeD::mydebug(__FUNCTION__, msg)
	#define DEBUG_MSG_N(format, ...) STreeD::mydebug_f(__FUNCTION__, format, __VA_ARGS__)
	#define DEBUG_MSG(...) GET_MACRO(__VA_ARGS__, DEBUG_MSG_N, DEBUG_MSG_N, DEBUG_MSG_N, DEBUG_MSG_N, DEBUG_MSG_N, DEBUG_MSG_N, DEBUG_MSG_N, DEBUG_MSG_1)(__VA_ARGS__)
	
	// Keep separate macros for explicit control if needed
	#define DEBUG_FMT(format, ...) STreeD::mydebug_f(__FUNCTION__, format, __VA_ARGS__)
	
	// Overloaded INFO_MSG - automatically chooses between simple and formatted  
	#define INFO_MSG_1(msg) STreeD::myinfo(__FUNCTION__, msg)
	#define INFO_MSG_N(format, ...) STreeD::myinfo_f(__FUNCTION__, format, __VA_ARGS__)
	#define INFO_MSG(...) GET_MACRO(__VA_ARGS__, INFO_MSG_N, INFO_MSG_N, INFO_MSG_N, INFO_MSG_N, INFO_MSG_N, INFO_MSG_N, INFO_MSG_N, INFO_MSG_1)(__VA_ARGS__)
	
	// Keep separate macros for explicit control if needed
	#define INFO_FMT(format, ...) STreeD::myinfo_f(__FUNCTION__, format, __VA_ARGS__)

	// Overloaded WARN_MSG - automatically chooses between simple and formatted
	#define WARN_MSG_1(msg) STreeD::mywarn(__FUNCTION__, msg)
	#define WARN_MSG_N(format, ...) STreeD::mywarn_f(__FUNCTION__, format, __VA_ARGS__)
	#define WARN_MSG(...) GET_MACRO(__VA_ARGS__, WARN_MSG_N, WARN_MSG_N, WARN_MSG_N, WARN_MSG_N, WARN_MSG_N, WARN_MSG_N, WARN_MSG_N, WARN_MSG_1)(__VA_ARGS__)

	// Keep separate macros for explicit control if needed
	#define WARN_FMT(format, ...) STreeD::mywarn_f(__FUNCTION__, format, __VA_ARGS__)

	// Overloaded ERROR_MSG - automatically chooses between simple and formatted
	#define ERROR_MSG_1(msg) STreeD::myerror(__FUNCTION__, msg)
	#define ERROR_MSG_N(format, ...) STreeD::myerror_f(__FUNCTION__, format, __VA_ARGS__)
	#define ERROR_MSG(...) GET_MACRO(__VA_ARGS__, ERROR_MSG_N, ERROR_MSG_N, ERROR_MSG_N, ERROR_MSG_N, ERROR_MSG_N, ERROR_MSG_N, ERROR_MSG_N, ERROR_MSG_1)(__VA_ARGS__)

		// Keep separate macros for explicit control if needed
	#define ERROR_FMT(format, ...) STreeD::myerror_f(__FUNCTION__, format, __VA_ARGS__)

	// Overloaded SUCCESS_MSG - automatically chooses between simple and formatted
	#define SUCCESS_MSG_1(msg) STreeD::mysuccess(__FUNCTION__, msg)
	#define SUCCESS_MSG_N(format, ...) STreeD::mysucces_f(__FUNCTION__, format, __VA_ARGS__)
	#define SUCCESS_MSG(...) GET_MACRO(__VA_ARGS__, SUCCESS_MSG_N, SUCCESS_MSG_N, SUCCESS_MSG_N, SUCCESS_MSG_N, SUCCESS_MSG_N, SUCCESS_MSG_N, SUCCESS_MSG_N, SUCCESS_MSG_1)(__VA_ARGS__)

		// Keep separate macros for explicit control if needed
	#define SUCCESS_FMT(format, ...) STreeD::mysuccess_f(__FUNCTION__, format, __VA_ARGS__)
}
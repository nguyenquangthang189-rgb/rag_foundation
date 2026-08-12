# SPECIFICATION - BUỔI 06

Tài liệu này chứa các chỉ dẫn thiết kế và giới hạn phát triển cho AI Agent thực hiện dự án Buổi 06.

## 1. Phạm vi Đọc/Ghi (Workspace Access)
AI Agent chỉ được phép đọc và làm việc trên các đường dẫn sau:
- `RAG/rag_foundation/buoi_05/output/chunks/` (Chỉ đọc dữ liệu chunk đã được xuất ra)
- `RAG/rag_foundation/buoi_05/.venv/` (Môi trường ảo Python)
- `RAG/rag_foundation/buoi_06/` (Thư mục làm việc chính)

**Nghiêm cấm đọc:**
- Source code của Buổi 5
- Tài liệu README của các buổi học trước
- Notebook files
- Lịch sử Git (git history)
- Bất kỳ thư mục nào khác ngoài phạm vi cho phép ở trên.

*Lưu ý: Buổi 5 được xem là một hộp đen (black box). Không tiến hành reverse engineering hay phân tích cách thức hoạt động của code Buổi 5.*

## 2. Môi trường Python (Python Environment)
- Sử dụng đúng trình thông dịch (interpreter) nằm trong: `RAG/rag_foundation/buoi_05/.venv/`
- Không tự ý tạo môi trường ảo (virtual environment) mới.

## 3. Quản lý Thư viện (Packages)
Chỉ cài đặt và sử dụng các thư viện sau:
- `streamlit`
- `google-genai`
- `chromadb`
- `psycopg`
- `python-dotenv`

*Tuyệt đối không cài đặt hoặc sử dụng các framework RAG khác (như LangChain, LlamaIndex, v.v.) trừ khi được chỉ định rõ.*

## 4. Phong cách lập trình (Coding Style)
- Ưu tiên tối đa: cấu trúc ít file nhất có thể, tối giản số lượng class và function, code thẳng thắn và dễ đọc.
- Không áp dụng các mẫu thiết kế phức tạp như: Repository pattern, Service layer, Dependency Injection (DI), Factory, hay cơ chế Plugin.

## 5. Phạm vi tính năng (Scope)
Ứng dụng chỉ tập trung vào các luồng nghiệp vụ cơ bản:
1. **Index**: Đưa dữ liệu vào database/vector store.
2. **Retrieval**: Tìm kiếm thông tin liên quan.
3. **Answer**: Tạo câu trả lời bằng LLM.
4. **Streamlit**: Giao diện người dùng đơn giản.

*Không phát triển thêm bất kỳ tính năng nào ngoài phạm vi này.*

## 6. Xử lý lỗi (Error Handling)
- Chỉ sử dụng các khối `try/except` tối thiểu để tránh sập ứng dụng.
- Không triển khai: cơ chế thử lại (retry), hệ thống ghi log phức tạp (logging), hay giám sát ứng dụng (monitoring).

## 7. Bảo mật (Security)
- Không in (print/log) các thông tin nhạy cảm như API Key, mật khẩu, hay chuỗi kết nối bảo mật.

## 8. Giới hạn kích thước code (Code Size)
- Tổng quy mô mã nguồn của dự án (Python) đặt mục tiêu từ **300 đến 500 dòng**.
- Nếu kích thước mã nguồn có xu hướng vượt quá **700 dòng**, cần phải tái cấu trúc và đơn giản hóa thiết kế ngay lập tức.

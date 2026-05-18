-- ============================================================
-- SKILLSDB_20 - База даних освітньо-бізнесової взаємодії
-- для блокчейн системи з Quadruple Helix моделлю
-- ВИПРАВЛЕНА ВЕРСІЯ - правильний порядок таблиць
-- ============================================================

DROP DATABASE IF EXISTS skillsdb_20;
CREATE DATABASE skillsdb_20 DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE skillsdb_20;

-- ============================================================
-- ЕТАП 1: НЕЗАЛЕЖНІ ДОВІДНИКОВІ ТАБЛИЦІ
-- ============================================================

-- 1. Таблиця: Країни (country)
CREATE TABLE country (
    CountryID INT AUTO_INCREMENT PRIMARY KEY,
    CountryName VARCHAR(100) NOT NULL UNIQUE COMMENT 'Назва країни',
    ISO3166_Alpha2 CHAR(2) COMMENT 'ISO код країни (UA, PL, DE)',
    INDEX idx_name (CountryName)
) ENGINE=InnoDB COMMENT='Довідник країн світу';

-- 2. Таблиця: Міста (city)
CREATE TABLE city (
    CityID INT AUTO_INCREMENT PRIMARY KEY,
    CityName VARCHAR(100) NOT NULL COMMENT 'Назва міста',
    INDEX idx_name (CityName)
) ENGINE=InnoDB COMMENT='Довідник міст';

-- 3. Таблиця: Зв'язок країн та міст (country_city)
CREATE TABLE country_city (
    CountryCityID INT AUTO_INCREMENT PRIMARY KEY,
    CountryID INT NOT NULL,
    CityID INT NOT NULL,
    FOREIGN KEY (CountryID) REFERENCES country(CountryID) ON DELETE CASCADE,
    FOREIGN KEY (CityID) REFERENCES city(CityID) ON DELETE CASCADE,
    UNIQUE KEY unique_country_city (CountryID, CityID),
    INDEX idx_country (CountryID),
    INDEX idx_city (CityID)
) ENGINE=InnoDB COMMENT='Географічна прив''язка міст до країн';

-- 4. Таблиця: Мови (language)
CREATE TABLE language (
    LanguageID INT AUTO_INCREMENT PRIMARY KEY,
    LanguageName VARCHAR(50) NOT NULL UNIQUE COMMENT 'Назва мови',
    ISO639_1 CHAR(2) COMMENT 'ISO 639-1 код мови (uk, en, ru)',
    INDEX idx_name (LanguageName)
) ENGINE=InnoDB COMMENT='Довідник світових мов';

-- 5. Таблиця: Рівні володіння навичками (proficiency_level)
CREATE TABLE proficiency_level (
    ProficiencyLevelID INT AUTO_INCREMENT PRIMARY KEY,
    ProficiencyLevelName ENUM('Beginner', 'Intermediate', 'Advanced', 'Expert', 'Master') NOT NULL COMMENT 'Рівень володіння',
    Description TEXT COMMENT 'Опис рівня компетентності',
    UNIQUE (ProficiencyLevelName)
) ENGINE=InnoDB COMMENT='Стандартизована шкала оцінювання компетентності';

-- 6. Таблиця: Форми навчання (education_form)
CREATE TABLE education_form (
    FormID INT AUTO_INCREMENT PRIMARY KEY,
    FormName ENUM('Full-time', 'Part-time', 'Distance', 'Evening') NOT NULL UNIQUE COMMENT 'Форма навчання',
    Description TEXT
) ENGINE=InnoDB COMMENT='Форми здобуття освіти';

-- 7. Таблиця: Роки навчання (education_year)
CREATE TABLE education_year (
    YearID INT AUTO_INCREMENT PRIMARY KEY,
    AcademicYear VARCHAR(9) NOT NULL UNIQUE COMMENT 'Навчальний рік (2024-2025)',
    StartDate DATE COMMENT 'Дата початку',
    EndDate DATE COMMENT 'Дата завершення',
    INDEX idx_year (AcademicYear)
) ENGINE=InnoDB COMMENT='Навчальні роки';

-- 8. Таблиця: Семестри (education_semester)
CREATE TABLE education_semester (
    SemesterID INT AUTO_INCREMENT PRIMARY KEY,
    YearID INT NOT NULL,
    SemesterNumber TINYINT NOT NULL COMMENT 'Номер семестру (1 або 2)',
    StartDate DATE,
    EndDate DATE,
    FOREIGN KEY (YearID) REFERENCES education_year(YearID) ON DELETE CASCADE,
    UNIQUE KEY unique_year_semester (YearID, SemesterNumber),
    INDEX idx_year (YearID)
) ENGINE=InnoDB COMMENT='Семестри навчального року';

-- 9. Таблиця: Категорії навичок (skill_category)
CREATE TABLE skill_category (
    CategoryID INT AUTO_INCREMENT PRIMARY KEY,
    CategoryName VARCHAR(100) NOT NULL UNIQUE COMMENT 'Назва категорії навичок',
    Description TEXT COMMENT 'Опис категорії',
    ParentCategoryID INT COMMENT 'Батьківська категорія (ієрархія)',
    FOREIGN KEY (ParentCategoryID) REFERENCES skill_category(CategoryID) ON DELETE SET NULL,
    INDEX idx_parent (ParentCategoryID)
) ENGINE=InnoDB COMMENT='Класифікація професійних та особистісних навичок';

-- 10. Таблиця: Навички (skill)
CREATE TABLE skill (
    SkillID INT AUTO_INCREMENT PRIMARY KEY,
    SkillName VARCHAR(100) NOT NULL COMMENT 'Назва навички',
    Description TEXT COMMENT 'Детальний опис навички',
    CategoryID INT NOT NULL COMMENT 'Категорія навички',
    skill_hash VARCHAR(64) COMMENT 'SHA-256 хеш для blockchain верифікації',
    FOREIGN KEY (CategoryID) REFERENCES skill_category(CategoryID) ON DELETE RESTRICT,
    INDEX idx_name (SkillName),
    INDEX idx_category (CategoryID),
    INDEX idx_hash (skill_hash)
) ENGINE=InnoDB COMMENT='Реєстр професійних та особистісних компетенцій';

-- 11. Таблиця: Категорії організацій (organization_category)
CREATE TABLE organization_category (
    CategoryID INT AUTO_INCREMENT PRIMARY KEY,
    ParentCategoryID INT COMMENT 'Батьківська категорія',
    CategoryName VARCHAR(50) NOT NULL COMMENT 'Назва категорії організації',
    FOREIGN KEY (ParentCategoryID) REFERENCES organization_category(CategoryID) ON DELETE SET NULL,
    INDEX idx_parent (ParentCategoryID)
) ENGINE=InnoDB COMMENT='Ієрархічна класифікація організацій';

-- ============================================================
-- ЕТАП 2: ОРГАНІЗАЦІЇ (базова таблиця для всіх типів)
-- ============================================================

-- 12. Таблиця: Організації (organization)
CREATE TABLE organization (
    OrganizationID INT AUTO_INCREMENT PRIMARY KEY,
    OrganizationName VARCHAR(200) NOT NULL COMMENT 'Повна назва організації',
    ShortName VARCHAR(50) COMMENT 'Коротка назва/абревіатура',
    node_type ENUM('EDUCATION', 'BUSINESS', 'REGULATOR', 'USER') NOT NULL COMMENT 'Тип вузла в Quadruple Helix',
    CategoryID INT NOT NULL,
    EDRPOU VARCHAR(10) UNIQUE COMMENT 'Код ЄДРПОУ (для українських організацій)',
    blockchain_node_address VARCHAR(42) COMMENT 'Адреса вузла в blockchain мережі',
    shard_id INT COMMENT 'ID шарду (0-119) для розподіленої системи',
    region ENUM('Kyiv', 'Lviv', 'Kharkiv', 'Dnipro', 'Odesa', 'Zaporizhzhia') COMMENT 'Географічний регіон для шардингу',
    is_active BOOLEAN DEFAULT TRUE COMMENT 'Активний статус організації',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (CategoryID) REFERENCES organization_category(CategoryID),
    INDEX idx_name (OrganizationName),
    INDEX idx_node_type (node_type),
    INDEX idx_edrpou (EDRPOU),
    INDEX idx_shard (shard_id),
    INDEX idx_region (region)
) ENGINE=InnoDB COMMENT='Реєстр всіх організацій системи з типом вузла';

-- ============================================================
-- ЕТАП 3: ПРИВАТНІ КОРИСТУВАЧІ
-- ============================================================

-- 13. Таблиця: Особи (person)
CREATE TABLE person (
    PersonID INT AUTO_INCREMENT PRIMARY KEY,
    FirstName VARCHAR(100) NOT NULL COMMENT 'Ім''я користувача',
    LastName VARCHAR(100) NOT NULL COMMENT 'Прізвище користувача',
    MiddleName VARCHAR(100) COMMENT 'По батькові',
    DateOfBirth DATE COMMENT 'Дата народження',
    Gender ENUM('Male', 'Female', 'Other') COMMENT 'Стать',
    organization_id INT COMMENT 'ID організації (для зв''язку)',
    blockchain_address VARCHAR(42) UNIQUE COMMENT 'Ethereum адреса користувача',
    public_key TEXT COMMENT 'Публічний ключ для криптографії',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    FOREIGN KEY (organization_id) REFERENCES organization(OrganizationID) ON DELETE SET NULL,
    INDEX idx_name (LastName, FirstName),
    INDEX idx_blockchain (blockchain_address)
) ENGINE=InnoDB COMMENT='Реєстр приватних користувачів системи';

-- 14. Таблиця: Контактна інформація (person_contact)
CREATE TABLE person_contact (
    ContactID INT AUTO_INCREMENT PRIMARY KEY,
    PersonID INT NOT NULL,
    Email VARCHAR(100) UNIQUE COMMENT 'Електронна пошта',
    Phone VARCHAR(20) COMMENT 'Номер телефону (+380XXXXXXXXX)',
    Address TEXT COMMENT 'Адреса проживання',
    EmergencyContact VARCHAR(100) COMMENT 'Екстрений контакт',
    EmergencyPhone VARCHAR(20) COMMENT 'Телефон екстреного контакту',
    FOREIGN KEY (PersonID) REFERENCES person(PersonID) ON DELETE CASCADE,
    INDEX idx_email (Email),
    INDEX idx_person (PersonID)
) ENGINE=InnoDB COMMENT='Контактні дані користувачів';

-- 15. Таблиця: Навички особи (person_skill)
CREATE TABLE person_skill (
    PersonSkillID INT AUTO_INCREMENT PRIMARY KEY,
    PersonID INT NOT NULL,
    SkillID INT NOT NULL,
    ProficiencyLevelID INT NOT NULL COMMENT 'Рівень володіння навичкою',
    AcquiredDate DATE COMMENT 'Дата отримання навички',
    LastUsedDate DATE COMMENT 'Остання дата використання',
    YearsOfExperience INT COMMENT 'Кількість років досвіду',
    blockchain_certificate_hash VARCHAR(64) COMMENT 'Хеш сертифікату в blockchain',
    FOREIGN KEY (PersonID) REFERENCES person(PersonID) ON DELETE CASCADE,
    FOREIGN KEY (SkillID) REFERENCES skill(SkillID) ON DELETE CASCADE,
    FOREIGN KEY (ProficiencyLevelID) REFERENCES proficiency_level(ProficiencyLevelID),
    INDEX idx_person (PersonID),
    INDEX idx_skill (SkillID),
    INDEX idx_cert_hash (blockchain_certificate_hash)
) ENGINE=InnoDB COMMENT='Зв''язок осіб з навичками та рівнем володіння';

-- 16. Таблиця: Мовні навички особи (person_language)
CREATE TABLE person_language (
    PersonLanguageID INT AUTO_INCREMENT PRIMARY KEY,
    PersonID INT NOT NULL,
    LanguageID INT NOT NULL,
    ProficiencyLevel ENUM('A1', 'A2', 'B1', 'B2', 'C1', 'C2') COMMENT 'Рівень володіння за CEFR',
    CertificationDate DATE COMMENT 'Дата отримання сертифікату',
    CertificateHash VARCHAR(64) COMMENT 'Хеш сертифікату мовного тесту',
    FOREIGN KEY (PersonID) REFERENCES person(PersonID) ON DELETE CASCADE,
    FOREIGN KEY (LanguageID) REFERENCES language(LanguageID) ON DELETE CASCADE,
    UNIQUE KEY unique_person_language (PersonID, LanguageID),
    INDEX idx_person (PersonID)
) ENGINE=InnoDB COMMENT='Мовні компетенції користувачів';

-- ============================================================
-- ЕТАП 4: ОСВІТНІ ЗАКЛАДИ
-- ============================================================

-- 17. Таблиця: Освітні організації (educational_organization)
CREATE TABLE educational_organization (
    EducationalOrganizationID INT AUTO_INCREMENT PRIMARY KEY,
    OrganizationID INT NOT NULL UNIQUE COMMENT 'Посилання на базову організацію',
    EducationType ENUM('University', 'College', 'School', 'Training Center', 'Academy') COMMENT 'Тип освітнього закладу',
    AccreditationLevel INT COMMENT 'Рівень акредитації (1-4)',
    LicenseNumber VARCHAR(50) COMMENT 'Номер ліцензії МОН',
    LicenseIssueDate DATE COMMENT 'Дата видачі ліцензії',
    RectorName VARCHAR(200) COMMENT 'ПІБ ректора/директора',
    Website VARCHAR(200) COMMENT 'Офіційний веб-сайт',
    FOREIGN KEY (OrganizationID) REFERENCES organization(OrganizationID) ON DELETE CASCADE,
    INDEX idx_type (EducationType),
    INDEX idx_license (LicenseNumber)
) ENGINE=InnoDB COMMENT='Додаткові дані про освітні заклади';

-- 18. Таблиця: Факультети (faculty)
CREATE TABLE faculty (
    FacultyID INT AUTO_INCREMENT PRIMARY KEY,
    FacultyName VARCHAR(200) NOT NULL COMMENT 'Назва факультету',
    EducationalOrganizationID INT NOT NULL,
    DeanName VARCHAR(200) COMMENT 'ПІБ декана',
    EstablishedYear YEAR COMMENT 'Рік заснування',
    FOREIGN KEY (EducationalOrganizationID) REFERENCES educational_organization(EducationalOrganizationID) ON DELETE CASCADE,
    INDEX idx_organization (EducationalOrganizationID)
) ENGINE=InnoDB COMMENT='Факультети освітніх закладів';

-- 19. Таблиця: Кафедри (educational_department)
CREATE TABLE educational_department (
    DepartmentID INT AUTO_INCREMENT PRIMARY KEY,
    DepartmentName VARCHAR(200) NOT NULL COMMENT 'Назва кафедри',
    FacultyID INT NOT NULL,
    HeadName VARCHAR(200) COMMENT 'Завідувач кафедри',
    FOREIGN KEY (FacultyID) REFERENCES faculty(FacultyID) ON DELETE CASCADE,
    INDEX idx_faculty (FacultyID)
) ENGINE=InnoDB COMMENT='Кафедри факультетів';

-- 20. Таблиця: Освітні спеціальності (education_specialty)
CREATE TABLE education_specialty (
    SpecialtyID INT AUTO_INCREMENT PRIMARY KEY,
    SpecialtyCode VARCHAR(10) NOT NULL UNIQUE COMMENT 'Код спеціальності (121, 122 тощо)',
    SpecialtyName VARCHAR(200) NOT NULL COMMENT 'Назва спеціальності',
    DepartmentID INT COMMENT 'Кафедра, що веде спеціальність',
    FOREIGN KEY (DepartmentID) REFERENCES educational_department(DepartmentID) ON DELETE SET NULL,
    INDEX idx_code (SpecialtyCode)
) ENGINE=InnoDB COMMENT='Освітні спеціальності за класифікатором';

-- 21. Таблиця: Студентські групи (student_group)
CREATE TABLE student_group (
    GroupID INT AUTO_INCREMENT PRIMARY KEY,
    GroupName VARCHAR(50) NOT NULL COMMENT 'Назва групи (ІТ-21, КІ-31)',
    SpecialtyID INT NOT NULL,
    CourseNumber TINYINT NOT NULL COMMENT 'Курс (1-4 для бакалавра, 1-2 для магістра)',
    FormID INT NOT NULL,
    YearID INT NOT NULL COMMENT 'Навчальний рік групи',
    FOREIGN KEY (SpecialtyID) REFERENCES education_specialty(SpecialtyID),
    FOREIGN KEY (FormID) REFERENCES education_form(FormID),
    FOREIGN KEY (YearID) REFERENCES education_year(YearID),
    INDEX idx_specialty (SpecialtyID),
    INDEX idx_year (YearID)
) ENGINE=InnoDB COMMENT='Академічні групи студентів';

-- 22. Таблиця: Студенти (student)
CREATE TABLE student (
    StudentID INT AUTO_INCREMENT PRIMARY KEY,
    PersonID INT NOT NULL UNIQUE COMMENT 'Посилання на особу',
    StudentNumber VARCHAR(20) UNIQUE COMMENT 'Номер студентського квитка',
    GroupID INT NOT NULL,
    EnrollmentDate DATE COMMENT 'Дата зарахування',
    ExpectedGraduationDate DATE COMMENT 'Очікувана дата випуску',
    CurrentStatus ENUM('Active', 'Academic Leave', 'Expelled', 'Graduated') DEFAULT 'Active',
    blockchain_student_id VARCHAR(64) COMMENT 'Унікальний ID студента в blockchain',
    FOREIGN KEY (PersonID) REFERENCES person(PersonID) ON DELETE CASCADE,
    FOREIGN KEY (GroupID) REFERENCES student_group(GroupID),
    INDEX idx_person (PersonID),
    INDEX idx_group (GroupID),
    INDEX idx_number (StudentNumber),
    INDEX idx_blockchain_id (blockchain_student_id)
) ENGINE=InnoDB COMMENT='Реєстр студентів (здобувачів освіти)';

-- 23. Таблиця: Навчальні дисципліни (education_discipline)
CREATE TABLE education_discipline (
    DisciplineID INT AUTO_INCREMENT PRIMARY KEY,
    DisciplineName VARCHAR(200) NOT NULL COMMENT 'Назва дисципліни',
    DisciplineCode VARCHAR(20) COMMENT 'Код дисципліни',
    DepartmentID INT COMMENT 'Кафедра, що викладає',
    CreditsECTS DECIMAL(3,1) COMMENT 'Кількість кредитів ЄКТС',
    FOREIGN KEY (DepartmentID) REFERENCES educational_department(DepartmentID) ON DELETE SET NULL,
    INDEX idx_name (DisciplineName),
    INDEX idx_code (DisciplineCode)
) ENGINE=InnoDB COMMENT='Каталог навчальних дисциплін';

-- 24. Таблиця: Викладачі (education_teacher)
CREATE TABLE education_teacher (
    TeacherID INT AUTO_INCREMENT PRIMARY KEY,
    PersonID INT NOT NULL UNIQUE,
    DepartmentID INT NOT NULL,
    PositionTitle VARCHAR(100) COMMENT 'Посада (професор, доцент, асистент)',
    AcademicDegree ENUM('None', 'PhD', 'Doctor of Sciences') COMMENT 'Науковий ступінь',
    AcademicTitle ENUM('None', 'Associate Professor', 'Professor') COMMENT 'Вчене звання',
    HireDate DATE COMMENT 'Дата прийняття на роботу',
    FOREIGN KEY (PersonID) REFERENCES person(PersonID) ON DELETE CASCADE,
    FOREIGN KEY (DepartmentID) REFERENCES educational_department(DepartmentID),
    INDEX idx_person (PersonID),
    INDEX idx_department (DepartmentID)
) ENGINE=InnoDB COMMENT='Педагогічний персонал з науковими ступенями';

-- 25. Таблиця: Навчальне навантаження (education_teaching_load)
CREATE TABLE education_teaching_load (
    LoadID INT AUTO_INCREMENT PRIMARY KEY,
    TeacherID INT NOT NULL,
    DisciplineID INT NOT NULL,
    GroupID INT NOT NULL,
    SemesterID INT NOT NULL,
    LectureHours INT DEFAULT 0 COMMENT 'Години лекцій',
    PracticeHours INT DEFAULT 0 COMMENT 'Години практичних',
    LabHours INT DEFAULT 0 COMMENT 'Години лабораторних',
    FOREIGN KEY (TeacherID) REFERENCES education_teacher(TeacherID) ON DELETE CASCADE,
    FOREIGN KEY (DisciplineID) REFERENCES education_discipline(DisciplineID),
    FOREIGN KEY (GroupID) REFERENCES student_group(GroupID),
    FOREIGN KEY (SemesterID) REFERENCES education_semester(SemesterID),
    UNIQUE KEY unique_load (TeacherID, DisciplineID, GroupID, SemesterID),
    INDEX idx_teacher (TeacherID),
    INDEX idx_semester (SemesterID)
) ENGINE=InnoDB COMMENT='Розподіл дисциплін між викладачами та групами';

-- 26. Таблиця: Документи про освіту (education_document)
CREATE TABLE education_document (
    DocumentID INT AUTO_INCREMENT PRIMARY KEY,
    StudentID INT NOT NULL,
    DocumentType ENUM('Diploma', 'Certificate', 'Transcript', 'Supplement') COMMENT 'Тип документа',
    DocumentSeries VARCHAR(10) COMMENT 'Серія документа',
    DocumentNumber VARCHAR(20) NOT NULL COMMENT 'Номер документа',
    IssueDate DATE COMMENT 'Дата видачі',
    SpecialtyID INT COMMENT 'Спеціальність випуску',
    QualificationLevel ENUM('Bachelor', 'Master', 'PhD') COMMENT 'Освітній рівень',
    HonorsDegree ENUM('None', 'With Honors', 'With Excellence') DEFAULT 'None',
    blockchain_document_hash VARCHAR(64) UNIQUE COMMENT 'Хеш документа в blockchain',
    ipfs_cid VARCHAR(100) COMMENT 'IPFS CID для зберігання NFT',
    FOREIGN KEY (StudentID) REFERENCES student(StudentID) ON DELETE CASCADE,
    FOREIGN KEY (SpecialtyID) REFERENCES education_specialty(SpecialtyID),
    UNIQUE KEY unique_document (DocumentSeries, DocumentNumber),
    INDEX idx_student (StudentID),
    INDEX idx_hash (blockchain_document_hash),
    INDEX idx_ipfs (ipfs_cid)
) ENGINE=InnoDB COMMENT='Дипломи та сертифікати з blockchain верифікацією';

-- 27. Таблиця: Контракти на навчання (education_contract)
CREATE TABLE education_contract (
    ContractID INT AUTO_INCREMENT PRIMARY KEY,
    StudentID INT NOT NULL,
    ContractNumber VARCHAR(30) UNIQUE NOT NULL,
    SignDate DATE COMMENT 'Дата підписання',
    StartDate DATE COMMENT 'Початок дії',
    EndDate DATE COMMENT 'Завершення дії',
    TuitionFee DECIMAL(10,2) COMMENT 'Вартість навчання (грн)',
    ContractType ENUM('Budget', 'Contract') COMMENT 'Форма фінансування',
    FOREIGN KEY (StudentID) REFERENCES student(StudentID) ON DELETE CASCADE,
    INDEX idx_student (StudentID),
    INDEX idx_number (ContractNumber)
) ENGINE=InnoDB COMMENT='Договори на здобуття освіти';

-- 28. Таблиця: Платежі за навчання (education_payments)
CREATE TABLE education_payments (
    PaymentID INT AUTO_INCREMENT PRIMARY KEY,
    ContractID INT NOT NULL,
    PaymentDate DATE NOT NULL,
    Amount DECIMAL(10,2) NOT NULL COMMENT 'Сума платежу (грн)',
    PaymentPeriod VARCHAR(20) COMMENT 'Період оплати (семестр, рік)',
    PaymentMethod ENUM('Cash', 'Bank Transfer', 'Card', 'Cryptocurrency') DEFAULT 'Bank Transfer',
    TransactionHash VARCHAR(66) COMMENT 'Хеш транзакції для crypto платежів',
    FOREIGN KEY (ContractID) REFERENCES education_contract(ContractID) ON DELETE CASCADE,
    INDEX idx_contract (ContractID),
    INDEX idx_date (PaymentDate)
) ENGINE=InnoDB COMMENT='Оплати за навчання';

-- 29. Таблиця: Оцінки студентів (education_grades)
CREATE TABLE education_grades (
    GradeID INT AUTO_INCREMENT PRIMARY KEY,
    StudentID INT NOT NULL,
    DisciplineID INT NOT NULL,
    SemesterID INT NOT NULL,
    Grade INT COMMENT 'Оцінка за 100-бальною шкалою',
    ECTSGrade ENUM('A', 'B', 'C', 'D', 'E', 'FX', 'F') COMMENT 'Оцінка ЄКТС',
    ExamDate DATE COMMENT 'Дата іспиту',
    TeacherID INT COMMENT 'Викладач, що виставив оцінку',
    grade_blockchain_hash VARCHAR(64) COMMENT 'Хеш оцінки для захисту від фальсифікації',
    FOREIGN KEY (StudentID) REFERENCES student(StudentID) ON DELETE CASCADE,
    FOREIGN KEY (DisciplineID) REFERENCES education_discipline(DisciplineID),
    FOREIGN KEY (SemesterID) REFERENCES education_semester(SemesterID),
    FOREIGN KEY (TeacherID) REFERENCES education_teacher(TeacherID),
    UNIQUE KEY unique_grade (StudentID, DisciplineID, SemesterID),
    INDEX idx_student (StudentID),
    INDEX idx_discipline (DisciplineID),
    INDEX idx_hash (grade_blockchain_hash),
    CONSTRAINT chk_grade CHECK (Grade BETWEEN 0 AND 100)
) ENGINE=InnoDB COMMENT='Академічна успішність студентів з blockchain захистом';

-- 30. Таблиця: Візова інформація (international_visa_information)
CREATE TABLE international_visa_information (
    VisaID INT AUTO_INCREMENT PRIMARY KEY,
    StudentID INT NOT NULL,
    VisaNumber VARCHAR(50) UNIQUE COMMENT 'Номер візи',
    VisaType VARCHAR(50) COMMENT 'Тип візи',
    IssueDate DATE COMMENT 'Дата видачі',
    ExpiryDate DATE COMMENT 'Термін дії',
    IssuingCountryID INT COMMENT 'Країна видачі',
    FOREIGN KEY (StudentID) REFERENCES student(StudentID) ON DELETE CASCADE,
    FOREIGN KEY (IssuingCountryID) REFERENCES country(CountryID),
    INDEX idx_student (StudentID),
    INDEX idx_expiry (ExpiryDate)
) ENGINE=InnoDB COMMENT='Візові дані іноземних студентів';

-- 31. Таблиця: Страхування (international_insurance)
CREATE TABLE international_insurance (
    InsuranceID INT AUTO_INCREMENT PRIMARY KEY,
    StudentID INT NOT NULL,
    PolicyNumber VARCHAR(50) UNIQUE COMMENT 'Номер полісу',
    InsuranceCompany VARCHAR(200) COMMENT 'Страхова компанія',
    StartDate DATE,
    EndDate DATE,
    CoverageAmount DECIMAL(12,2) COMMENT 'Сума покриття',
    FOREIGN KEY (StudentID) REFERENCES student(StudentID) ON DELETE CASCADE,
    INDEX idx_student (StudentID),
    INDEX idx_policy (PolicyNumber)
) ENGINE=InnoDB COMMENT='Страхові поліси іноземних студентів';

-- 32. Таблиця: Проживання студентів (international_student_accommodation)
CREATE TABLE international_student_accommodation (
    AccommodationID INT AUTO_INCREMENT PRIMARY KEY,
    StudentID INT NOT NULL,
    AccommodationType ENUM('Dormitory', 'Apartment', 'Host Family', 'Other') COMMENT 'Тип проживання',
    Address TEXT COMMENT 'Адреса проживання',
    StartDate DATE,
    EndDate DATE,
    MonthlyRent DECIMAL(10,2) COMMENT 'Щомісячна плата (грн)',
    FOREIGN KEY (StudentID) REFERENCES student(StudentID) ON DELETE CASCADE,
    INDEX idx_student (StudentID)
) ENGINE=InnoDB COMMENT='Інформація про проживання іноземних студентів';

-- 33. Таблиця: Мовна підготовка (international_language_training)
CREATE TABLE international_language_training (
    TrainingID INT AUTO_INCREMENT PRIMARY KEY,
    StudentID INT NOT NULL,
    LanguageID INT NOT NULL,
    CourseLevel VARCHAR(10) COMMENT 'Рівень курсу (A1-C2)',
    StartDate DATE,
    EndDate DATE,
    InstructorName VARCHAR(200),
    CompletionStatus ENUM('In Progress', 'Completed', 'Dropped') DEFAULT 'In Progress',
    FOREIGN KEY (StudentID) REFERENCES student(StudentID) ON DELETE CASCADE,
    FOREIGN KEY (LanguageID) REFERENCES language(LanguageID),
    INDEX idx_student (StudentID)
) ENGINE=InnoDB COMMENT='Мовна підготовка іноземних студентів';

-- ============================================================
-- ЕТАП 5: БІЗНЕС ОРГАНІЗАЦІЇ
-- ============================================================

-- 34. Таблиця: Відділи організацій (department)
CREATE TABLE department (
    DepartmentID INT AUTO_INCREMENT PRIMARY KEY,
    DepartmentName VARCHAR(100) NOT NULL COMMENT 'Назва відділу',
    OrganizationID INT NOT NULL,
    ParentDepartmentID INT COMMENT 'Батьківський відділ (ієрархія)',
    HeadPersonID INT COMMENT 'Керівник відділу',
    FOREIGN KEY (OrganizationID) REFERENCES organization(OrganizationID) ON DELETE CASCADE,
    FOREIGN KEY (ParentDepartmentID) REFERENCES department(DepartmentID) ON DELETE SET NULL,
    FOREIGN KEY (HeadPersonID) REFERENCES person(PersonID) ON DELETE SET NULL,
    INDEX idx_organization (OrganizationID),
    INDEX idx_parent (ParentDepartmentID),
    INDEX idx_name (DepartmentName)
) ENGINE=InnoDB COMMENT='Структурні підрозділи бізнес організацій';

-- 35. Таблиця: Посади (job_position) - перейменовано щоб уникнути зарезервованого слова
CREATE TABLE job_position (
    PositionID INT AUTO_INCREMENT PRIMARY KEY,
    PositionName VARCHAR(100) NOT NULL COMMENT 'Назва посади',
    DepartmentID INT NOT NULL,
    SeniorityLevel ENUM('Junior', 'Middle', 'Senior', 'Lead', 'Manager', 'Director') COMMENT 'Рівень посади',
    RequiredSkills TEXT COMMENT 'Необхідні навички (JSON масив SkillID)',
    FOREIGN KEY (DepartmentID) REFERENCES department(DepartmentID) ON DELETE CASCADE,
    INDEX idx_department (DepartmentID),
    INDEX idx_name (PositionName)
) ENGINE=InnoDB COMMENT='Довідник посад в організаціях';

-- 36. Таблиця: Філії (branch)
CREATE TABLE branch (
    BranchID INT AUTO_INCREMENT PRIMARY KEY,
    BranchName VARCHAR(100) NOT NULL COMMENT 'Назва філії',
    BranchAddress VARCHAR(200) COMMENT 'Адреса філії',
    OrganizationID INT NOT NULL,
    CityID INT COMMENT 'Місто розташування',
    HeadPersonID INT COMMENT 'Керівник філії',
    FOREIGN KEY (OrganizationID) REFERENCES organization(OrganizationID) ON DELETE CASCADE,
    FOREIGN KEY (CityID) REFERENCES city(CityID),
    FOREIGN KEY (HeadPersonID) REFERENCES person(PersonID) ON DELETE SET NULL,
    INDEX idx_organization (OrganizationID),
    INDEX idx_city (CityID)
) ENGINE=InnoDB COMMENT='Географічні філії бізнес організацій';

-- 37. Таблиця: Розташування організацій (organization_location)
CREATE TABLE organization_location (
    LocationID INT AUTO_INCREMENT PRIMARY KEY,
    OrganizationID INT NOT NULL,
    CityID INT NOT NULL,
    Address TEXT COMMENT 'Детальна адреса',
    IsHeadquarters BOOLEAN DEFAULT FALSE COMMENT 'Чи є головним офісом',
    FOREIGN KEY (OrganizationID) REFERENCES organization(OrganizationID) ON DELETE CASCADE,
    FOREIGN KEY (CityID) REFERENCES city(CityID),
    INDEX idx_organization (OrganizationID),
    INDEX idx_city (CityID)
) ENGINE=InnoDB COMMENT='Географічна прив''язка організацій';

-- 38. Таблиця: Ставки зарплат (salary_rate)
CREATE TABLE salary_rate (
    SalaryRateID INT AUTO_INCREMENT PRIMARY KEY,
    PositionID INT NOT NULL,
    MinSalary DECIMAL(10,2) COMMENT 'Мінімальна зарплата (грн)',
    MaxSalary DECIMAL(10,2) COMMENT 'Максимальна зарплата (грн)',
    Currency ENUM('UAH', 'USD', 'EUR') DEFAULT 'UAH',
    EffectiveDate DATE COMMENT 'Дата набуття чинності',
    FOREIGN KEY (PositionID) REFERENCES job_position(PositionID) ON DELETE CASCADE,
    INDEX idx_position (PositionID),
    INDEX idx_date (EffectiveDate)
) ENGINE=InnoDB COMMENT='Фінансові параметри посад';

-- 39. Таблиця: Досвід роботи (experience)
CREATE TABLE experience (
    ExperienceID INT AUTO_INCREMENT PRIMARY KEY,
    StartDate DATE NOT NULL COMMENT 'Дата початку роботи',
    EndDate DATE COMMENT 'Дата завершення (NULL = поточна)',
    ActivityType ENUM('Seminar', 'Training', 'Round Table', 'Conference', 'Publication', 
                      'Volunteering', 'Competition', 'Commission', 'Project', 'Employment', 'Internship', 'Other') NOT NULL,
    DocumentType ENUM('Certificate', 'Diploma', 'Reference', 'Contract', 'Other') NULL,
    AdditionalInfo TEXT COMMENT 'Додаткова інформація',
    PersonID INT NOT NULL,
    OrganizationID INT COMMENT 'Організація, де здобувався досвід',
    blockchain_experience_hash VARCHAR(64) COMMENT 'Хеш підтвердження досвіду',
    tokens_earned INT DEFAULT 0 COMMENT 'Токени, зароблені за практичну роботу',
    FOREIGN KEY (PersonID) REFERENCES person(PersonID) ON DELETE CASCADE,
    FOREIGN KEY (OrganizationID) REFERENCES organization(OrganizationID) ON DELETE SET NULL,
    INDEX idx_person (PersonID),
    INDEX idx_organization (OrganizationID),
    INDEX idx_dates (StartDate, EndDate),
    INDEX idx_hash (blockchain_experience_hash)
) ENGINE=InnoDB COMMENT='Професійний досвід та діяльність користувачів';

-- 40. Таблиця: Комплексний зв'язок досвіду (person_organization_experience_position)
CREATE TABLE person_organization_experience_position (
    POEPID INT AUTO_INCREMENT PRIMARY KEY,
    PersonID INT NOT NULL,
    OrganizationID INT NOT NULL,
    ExperienceID INT NOT NULL,
    PositionID INT NOT NULL,
    StartDate DATE NOT NULL,
    EndDate DATE COMMENT 'NULL для поточної позиції',
    IsCurrentPosition BOOLEAN DEFAULT FALSE,
    ResponsibilitiesJSON TEXT COMMENT 'Обов''язки у форматі JSON',
    AchievementsJSON TEXT COMMENT 'Досягнення у форматі JSON',
    FOREIGN KEY (PersonID) REFERENCES person(PersonID) ON DELETE CASCADE,
    FOREIGN KEY (OrganizationID) REFERENCES organization(OrganizationID) ON DELETE CASCADE,
    FOREIGN KEY (ExperienceID) REFERENCES experience(ExperienceID) ON DELETE CASCADE,
    FOREIGN KEY (PositionID) REFERENCES job_position(PositionID) ON DELETE CASCADE,
    INDEX idx_person (PersonID),
    INDEX idx_organization (OrganizationID),
    INDEX idx_experience (ExperienceID),
    INDEX idx_current (IsCurrentPosition)
) ENGINE=InnoDB COMMENT='Комплексний зв''язок професійної траєкторії';

-- 41. Таблиця: Підтвердження навичок (skill_endorsement)
CREATE TABLE skill_endorsement (
    EndorsementID INT AUTO_INCREMENT PRIMARY KEY,
    PersonSkillID INT NOT NULL COMMENT 'Навичка особи для підтвердження',
    EndorserOrganizationID INT NOT NULL COMMENT 'Організація, що підтверджує',
    EndorserPersonID INT COMMENT 'Особа-підтверджувач (опційно)',
    EndorsementDate DATE NOT NULL,
    Comments TEXT COMMENT 'Коментарі про підтвердження',
    blockchain_endorsement_hash VARCHAR(64) COMMENT 'Хеш підтвердження в blockchain',
    VerificationStatus ENUM('Pending', 'Verified', 'Rejected') DEFAULT 'Pending',
    FOREIGN KEY (PersonSkillID) REFERENCES person_skill(PersonSkillID) ON DELETE CASCADE,
    FOREIGN KEY (EndorserOrganizationID) REFERENCES organization(OrganizationID) ON DELETE CASCADE,
    FOREIGN KEY (EndorserPersonID) REFERENCES person(PersonID) ON DELETE SET NULL,
    INDEX idx_person_skill (PersonSkillID),
    INDEX idx_endorser_org (EndorserOrganizationID),
    INDEX idx_date (EndorsementDate),
    INDEX idx_hash (blockchain_endorsement_hash)
) ENGINE=InnoDB COMMENT='Валідація навичок від зовнішніх організацій';

-- 42. Таблиця: Вакансії (job_vacancy)
CREATE TABLE job_vacancy (
    VacancyID INT AUTO_INCREMENT PRIMARY KEY,
    OrganizationID INT NOT NULL,
    PositionID INT NOT NULL,
    VacancyTitle VARCHAR(200) NOT NULL COMMENT 'Назва вакансії',
    Description TEXT COMMENT 'Опис вакансії',
    RequiredSkillsJSON TEXT COMMENT 'Необхідні навички (JSON)',
    SalaryMin DECIMAL(10,2),
    SalaryMax DECIMAL(10,2),
    PostedDate DATE NOT NULL,
    ClosingDate DATE,
    Status ENUM('Open', 'Closed', 'Filled') DEFAULT 'Open',
    FOREIGN KEY (OrganizationID) REFERENCES organization(OrganizationID) ON DELETE CASCADE,
    FOREIGN KEY (PositionID) REFERENCES job_position(PositionID),
    INDEX idx_organization (OrganizationID),
    INDEX idx_status (Status),
    INDEX idx_posted (PostedDate)
) ENGINE=InnoDB COMMENT='Відкриті вакансії від бізнес організацій';

-- ============================================================
-- ЕТАП 6: РЕГУЛЯТОРНИЙ ОРГАН
-- ============================================================

-- 43. Таблиця: Регуляторні документи (regulatory_document)
CREATE TABLE regulatory_document (
    DocumentID INT AUTO_INCREMENT PRIMARY KEY,
    RegulatorOrganizationID INT NOT NULL COMMENT 'Регулятор, що видав документ',
    DocumentType ENUM('Law', 'Regulation', 'License', 'Accreditation', 'Directive', 'Standard') NOT NULL,
    DocumentNumber VARCHAR(50) NOT NULL COMMENT 'Номер документа',
    DocumentTitle VARCHAR(300) NOT NULL COMMENT 'Назва документа',
    IssueDate DATE NOT NULL COMMENT 'Дата видачі',
    EffectiveDate DATE COMMENT 'Дата набуття чинності',
    ExpiryDate DATE COMMENT 'Термін дії (якщо є)',
    DocumentText TEXT COMMENT 'Текст документа',
    blockchain_document_hash VARCHAR(64) UNIQUE COMMENT 'Хеш документа в blockchain',
    ipfs_cid VARCHAR(100) COMMENT 'IPFS CID документа',
    FOREIGN KEY (RegulatorOrganizationID) REFERENCES organization(OrganizationID) ON DELETE CASCADE,
    INDEX idx_regulator (RegulatorOrganizationID),
    INDEX idx_type (DocumentType),
    INDEX idx_number (DocumentNumber),
    INDEX idx_hash (blockchain_document_hash)
) ENGINE=InnoDB COMMENT='Нормативно-правові документи регуляторних органів';

-- 44. Таблиця: Ліцензії освітніх закладів (education_license)
CREATE TABLE education_license (
    LicenseID INT AUTO_INCREMENT PRIMARY KEY,
    EducationalOrganizationID INT NOT NULL,
    LicenseNumber VARCHAR(50) UNIQUE NOT NULL,
    IssueDate DATE NOT NULL,
    ExpiryDate DATE,
    IssuedByOrganizationID INT NOT NULL COMMENT 'Регулятор, що видав ліцензію',
    LicenseScope TEXT COMMENT 'Спеціальності та рівні освіти',
    Status ENUM('Active', 'Suspended', 'Revoked', 'Expired') DEFAULT 'Active',
    blockchain_license_hash VARCHAR(64) COMMENT 'Хеш ліцензії в blockchain',
    FOREIGN KEY (EducationalOrganizationID) REFERENCES educational_organization(EducationalOrganizationID) ON DELETE CASCADE,
    FOREIGN KEY (IssuedByOrganizationID) REFERENCES organization(OrganizationID),
    INDEX idx_education_org (EducationalOrganizationID),
    INDEX idx_issuer (IssuedByOrganizationID),
    INDEX idx_status (Status),
    INDEX idx_hash (blockchain_license_hash)
) ENGINE=InnoDB COMMENT='Ліцензії на освітню діяльність';

-- 45. Таблиця: Акредитації (accreditation)
CREATE TABLE accreditation (
    AccreditationID INT AUTO_INCREMENT PRIMARY KEY,
    EducationalOrganizationID INT NOT NULL,
    SpecialtyID INT COMMENT 'Акредитація спеціальності',
    AccreditationLevel INT COMMENT 'Рівень акредитації (1-4)',
    CertificateNumber VARCHAR(50) UNIQUE,
    IssueDate DATE NOT NULL,
    ExpiryDate DATE,
    IssuedByOrganizationID INT NOT NULL COMMENT 'Акредитаційний орган',
    Status ENUM('Active', 'Expired', 'Revoked') DEFAULT 'Active',
    blockchain_accreditation_hash VARCHAR(64),
    FOREIGN KEY (EducationalOrganizationID) REFERENCES educational_organization(EducationalOrganizationID) ON DELETE CASCADE,
    FOREIGN KEY (SpecialtyID) REFERENCES education_specialty(SpecialtyID),
    FOREIGN KEY (IssuedByOrganizationID) REFERENCES organization(OrganizationID),
    INDEX idx_education_org (EducationalOrganizationID),
    INDEX idx_specialty (SpecialtyID),
    INDEX idx_status (Status)
) ENGINE=InnoDB COMMENT='Акредитації освітніх програм';

-- 46. Таблиця: Аудити та перевірки (audit_inspection)
CREATE TABLE audit_inspection (
    InspectionID INT AUTO_INCREMENT PRIMARY KEY,
    InspectedOrganizationID INT NOT NULL COMMENT 'Організація, що перевіряється',
    InspectorOrganizationID INT NOT NULL COMMENT 'Регулятор-інспектор',
    InspectionType ENUM('Planned', 'Unscheduled', 'Follow-up') NOT NULL,
    InspectionDate DATE NOT NULL,
    InspectionScope TEXT COMMENT 'Предмет перевірки',
    Findings TEXT COMMENT 'Результати перевірки',
    ComplianceStatus ENUM('Compliant', 'Minor Issues', 'Major Issues', 'Non-compliant') DEFAULT 'Compliant',
    ActNumber VARCHAR(50) COMMENT 'Номер акту перевірки',
    blockchain_audit_hash VARCHAR(64) COMMENT 'Хеш акту в blockchain',
    FOREIGN KEY (InspectedOrganizationID) REFERENCES organization(OrganizationID) ON DELETE CASCADE,
    FOREIGN KEY (InspectorOrganizationID) REFERENCES organization(OrganizationID),
    INDEX idx_inspected (InspectedOrganizationID),
    INDEX idx_inspector (InspectorOrganizationID),
    INDEX idx_date (InspectionDate),
    INDEX idx_compliance (ComplianceStatus)
) ENGINE=InnoDB COMMENT='Аудити та інспекції регуляторних органів';

-- 47. Таблиця: Скарги та звернення (complaint)
CREATE TABLE complaint (
    ComplaintID INT AUTO_INCREMENT PRIMARY KEY,
    ComplainantPersonID INT COMMENT 'Особа, що подала скаргу',
    TargetOrganizationID INT NOT NULL COMMENT 'Організація-відповідач',
    ReceivedByOrganizationID INT NOT NULL COMMENT 'Регулятор, що прийняв скаргу',
    ComplaintDate DATE NOT NULL,
    ComplaintType ENUM('Quality', 'Discrimination', 'Financial', 'Safety', 'Other') NOT NULL,
    Description TEXT NOT NULL,
    Status ENUM('Received', 'Under Review', 'Resolved', 'Rejected', 'Escalated') DEFAULT 'Received',
    ResolutionDate DATE,
    ResolutionDetails TEXT,
    FOREIGN KEY (ComplainantPersonID) REFERENCES person(PersonID) ON DELETE SET NULL,
    FOREIGN KEY (TargetOrganizationID) REFERENCES organization(OrganizationID) ON DELETE CASCADE,
    FOREIGN KEY (ReceivedByOrganizationID) REFERENCES organization(OrganizationID),
    INDEX idx_complainant (ComplainantPersonID),
    INDEX idx_target (TargetOrganizationID),
    INDEX idx_regulator (ReceivedByOrganizationID),
    INDEX idx_status (Status),
    INDEX idx_date (ComplaintDate)
) ENGINE=InnoDB COMMENT='Скарги та звернення до регуляторних органів';

-- ============================================================
-- ЕТАП 7: ПРОДУКТИ ТА ТОКЕНІЗАЦІЯ
-- ============================================================

-- 48. Таблиця: Продукти/Проекти (product)
CREATE TABLE product (
    ProductID INT AUTO_INCREMENT PRIMARY KEY,
    ProductName VARCHAR(200) NOT NULL COMMENT 'Назва продукту/проекту',
    OrganizationID INT NOT NULL COMMENT 'Організація-власник',
    Description TEXT COMMENT 'Опис продукту',
    ProductType ENUM('Software', 'Hardware', 'Service', 'Research', 'Educational', 'Other') NOT NULL,
    LaunchDate DATE COMMENT 'Дата запуску',
    Status ENUM('Development', 'Active', 'Maintenance', 'Deprecated') DEFAULT 'Development',
    TechnologyStack TEXT COMMENT 'Технологічний стек (JSON)',
    TeamSize INT COMMENT 'Розмір команди',
    Budget DECIMAL(15,2) COMMENT 'Бюджет проекту (грн)',
    FOREIGN KEY (OrganizationID) REFERENCES organization(OrganizationID) ON DELETE CASCADE,
    INDEX idx_organization (OrganizationID),
    INDEX idx_type (ProductType),
    INDEX idx_status (Status),
    INDEX idx_name (ProductName)
) ENGINE=InnoDB COMMENT='Продукти та проекти організацій';

-- 49. Таблиця: Участь у проектах (product_participant)
CREATE TABLE product_participant (
    ParticipantID INT AUTO_INCREMENT PRIMARY KEY,
    ProductID INT NOT NULL,
    PersonID INT NOT NULL,
    Role VARCHAR(100) COMMENT 'Роль в проекті (Developer, Manager, Designer)',
    StartDate DATE NOT NULL,
    EndDate DATE COMMENT 'NULL для активної участі',
    ContributionDescription TEXT COMMENT 'Опис внеску',
    tokens_earned INT DEFAULT 0 COMMENT 'Токени за участь у проекті',
    FOREIGN KEY (ProductID) REFERENCES product(ProductID) ON DELETE CASCADE,
    FOREIGN KEY (PersonID) REFERENCES person(PersonID) ON DELETE CASCADE,
    INDEX idx_product (ProductID),
    INDEX idx_person (PersonID),
    INDEX idx_active (EndDate)
) ENGINE=InnoDB COMMENT='Участь осіб у продуктах та проектах';

-- 50. Таблиця: Токени системи (blockchain_token)
CREATE TABLE blockchain_token (
    TokenID INT AUTO_INCREMENT PRIMARY KEY,
    PersonID INT NOT NULL COMMENT 'Власник токенів',
    TokenBalance INT DEFAULT 0 COMMENT 'Баланс токенів (ERC-20)',
    TokensEarned INT DEFAULT 0 COMMENT 'Загальна кількість зароблених токенів',
    TokensSpent INT DEFAULT 0 COMMENT 'Витрачені токени',
    LastTransactionDate TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    wallet_address VARCHAR(42) UNIQUE COMMENT 'Ethereum адреса гаманця',
    FOREIGN KEY (PersonID) REFERENCES person(PersonID) ON DELETE CASCADE,
    INDEX idx_person (PersonID),
    INDEX idx_wallet (wallet_address),
    INDEX idx_balance (TokenBalance)
) ENGINE=InnoDB COMMENT='Токени користувачів в системі ($0.01 за токен)';

-- 51. Таблиця: Транзакції токенів (token_transaction)
CREATE TABLE token_transaction (
    TransactionID INT AUTO_INCREMENT PRIMARY KEY,
    FromPersonID INT COMMENT 'Відправник (NULL для нарахувань)',
    ToPersonID INT NOT NULL COMMENT 'Отримувач',
    Amount INT NOT NULL COMMENT 'Кількість токенів',
    TransactionType ENUM('Reward', 'Payment', 'Transfer', 'Fee', 'Burn') NOT NULL,
    RelatedEntityType ENUM('Experience', 'Product', 'Endorsement', 'Document', 'Other') COMMENT 'Тип зв''язаної сутності',
    RelatedEntityID INT COMMENT 'ID зв''язаної сутності',
    TransactionDate TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    blockchain_tx_hash VARCHAR(66) UNIQUE COMMENT 'Хеш транзакції в blockchain',
    Description TEXT COMMENT 'Опис транзакції',
    FOREIGN KEY (FromPersonID) REFERENCES person(PersonID) ON DELETE SET NULL,
    FOREIGN KEY (ToPersonID) REFERENCES person(PersonID) ON DELETE CASCADE,
    INDEX idx_from (FromPersonID),
    INDEX idx_to (ToPersonID),
    INDEX idx_date (TransactionDate),
    INDEX idx_type (TransactionType),
    INDEX idx_tx_hash (blockchain_tx_hash)
) ENGINE=InnoDB COMMENT='Історія токенних транзакцій';

-- 52. Таблиця: NFT сертифікати (nft_certificate)
CREATE TABLE nft_certificate (
    NFTID INT AUTO_INCREMENT PRIMARY KEY,
    PersonID INT NOT NULL COMMENT 'Власник NFT',
    CertificateType ENUM('Diploma', 'Skill', 'Achievement', 'License', 'Accreditation') NOT NULL,
    RelatedDocumentID INT COMMENT 'ID документа (education_document, skill_endorsement)',
    TokenID VARCHAR(100) UNIQUE COMMENT 'Унікальний ID токена (ERC-721)',
    ContractAddress VARCHAR(64) COMMENT 'Адреса смарт-контракту',
    ipfs_metadata_cid VARCHAR(100) COMMENT 'IPFS CID метаданих',
    ipfs_image_cid VARCHAR(100) COMMENT 'IPFS CID зображення',
    MintDate TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    blockchain_mint_hash VARCHAR(66) COMMENT 'Хеш транзакції створення NFT',
    FOREIGN KEY (PersonID) REFERENCES person(PersonID) ON DELETE CASCADE,
    INDEX idx_person (PersonID),
    INDEX idx_type (CertificateType),
    INDEX idx_token (TokenID),
    INDEX idx_contract (ContractAddress)
) ENGINE=InnoDB COMMENT='NFT сертифікати для верифікації досягнень';

-- ============================================================
-- ВСТАВКА ДОВІДНИКОВИХ ДАНИХ
-- ============================================================

-- Рівні володіння навичками
INSERT INTO proficiency_level (ProficiencyLevelName, Description) VALUES
('Beginner', 'Початковий рівень володіння'),
('Intermediate', 'Середній рівень, самостійне виконання'),
('Advanced', 'Просунутий рівень, комплексні завдання'),
('Expert', 'Експертний рівень, розробка методологій'),
('Master', 'Майстер, визнаний лідер у галузі');

-- Форми навчання
INSERT INTO education_form (FormName, Description) VALUES
('Full-time', 'Денна форма навчання'),
('Part-time', 'Заочна форма навчання'),
('Distance', 'Дистанційна форма навчання'),
('Evening', 'Вечірня форма навчання');

-- Країни
INSERT INTO country (CountryName, ISO3166_Alpha2) VALUES
('Україна', 'UA'),
('Польща', 'PL'),
('Німеччина', 'DE'),
('США', 'US'),
('Великобританія', 'GB'),
('Франція', 'FR'),
('Нідерланди', 'NL'),
('Чехія', 'CZ'),
('Румунія', 'RO'),
('Словаччина', 'SK');

-- Міста України
INSERT INTO city (CityName) VALUES
('Київ'),
('Харків'),
('Одеса'),
('Дніпро'),
('Донецьк'),
('Запоріжжя'),
('Львів'),
('Кривий Ріг'),
('Миколаїв'),
('Маріуполь'),
('Луганськ'),
('Вінниця'),
('Херсон'),
('Полтава'),
('Чернігів'),
('Черкаси'),
('Житомир'),
('Суми'),
('Хмельницький'),
('Чернівці'),
('Рівне'),
('Тернопіль'),
('Івано-Франківськ'),
('Луцьк'),
('Ужгород');

-- Зв'язок України та міст
INSERT INTO country_city (CountryID, CityID)
SELECT 1, CityID FROM city WHERE CityID BETWEEN 1 AND 25;

-- Мови
INSERT INTO language (LanguageName, ISO639_1) VALUES
('Українська', 'uk'),
('Англійська', 'en'),
('Німецька', 'de'),
('Польська', 'pl'),
('Французька', 'fr'),
('Іспанська', 'es'),
('Китайська', 'zh'),
('Російська', 'ru'),
('Італійська', 'it'),
('Японська', 'ja');

-- Категорії навичок
INSERT INTO skill_category (CategoryName, Description, ParentCategoryID) VALUES
('Інформаційні технології', 'Технічні навички в галузі ІТ', NULL),
('Програмування', 'Мови програмування та фреймворки', 1),
('Бази даних', 'Робота з СУБД та хмарними сховищами', 1),
('Штучний інтелект', 'ML, DL, NLP та комп''ютерний зір', 1),
('Блокчейн', 'Розробка decentralized додатків', 1),
('Бізнес навички', 'Управлінські та аналітичні навички', NULL),
('Менеджмент', 'Управління проектами та командами', 6),
('Маркетинг', 'Digital та традиційний маркетинг', 6),
('Фінанси', 'Фінансовий аналіз та управління', 6),
('М''які навички', 'Soft skills для ефективної роботи', NULL),
('Комунікація', 'Вербальна та письмова комунікація', 10),
('Лідерство', 'Управління та мотивація команд', 10),
('Дизайн', 'Графічний дизайн та UX/UI', NULL),
('Інженерія', 'Інженерні спеціальності', NULL),
('Природничі науки', 'Фізика, хімія, біологія', NULL);

-- Навички
INSERT INTO skill (SkillName, Description, CategoryID) VALUES
('Python', 'Мова програмування для ML, web, automation', 2),
('JavaScript', 'Frontend та backend розробка', 2),
('Java', 'Enterprise розробка та Android', 2),
('C++', 'Системне програмування та ігри', 2),
('Go', 'Backend та мікросервіси', 2),
('Solidity', 'Smart contracts для Ethereum', 5),
('React', 'Frontend JavaScript фреймворк', 2),
('Node.js', 'JavaScript runtime для backend', 2),
('Django', 'Python web framework', 2),
('Spring Boot', 'Java framework для мікросервісів', 2),
('MySQL', 'Реляційна СУБД', 3),
('PostgreSQL', 'Розширена реляційна СУБД', 3),
('MongoDB', 'NoSQL документо-орієнтована БД', 3),
('Redis', 'In-memory кеш та брокер повідомлень', 3),
('Machine Learning', 'Алгоритми навчання моделей', 4),
('Deep Learning', 'Нейронні мережі та CNN/RNN', 4),
('TensorFlow', 'ML фреймворк від Google', 4),
('PyTorch', 'ML фреймворк від Meta', 4),
('Natural Language Processing', 'Обробка природної мови', 4),
('Computer Vision', 'Комп''ютерний зір та розпізнавання', 4),
('Ethereum', 'Ethereum blockchain та Web3', 5),
('Smart Contracts', 'Розробка смарт-контрактів', 5),
('DeFi', 'Децентралізовані фінанси', 5),
('Web3.js', 'JavaScript бібліотека для Ethereum', 5),
('Project Management', 'Управління проектами', 7),
('Agile/Scrum', 'Agile методології', 7),
('Business Analysis', 'Аналіз бізнес-процесів', 6),
('Digital Marketing', 'Цифровий маркетинг', 8),
('SEO', 'Пошукова оптимізація', 8),
('Financial Modeling', 'Фінансове моделювання', 9),
('Лідерство', 'Leadership та управління командами', 12),
('Комунікація', 'Ефективна комунікація', 11),
('Критичне мислення', 'Аналітичне мислення', 10),
('Робота в команді', 'Teamwork та колаборація', 10),
('UI/UX Design', 'Дизайн користувацьких інтерфейсів', 13),
('Figma', 'Інструмент для UI дизайну', 13),
('Adobe Photoshop', 'Графічний редактор', 13);

-- Категорії організацій
INSERT INTO organization_category (CategoryName, ParentCategoryID) VALUES
('Освітні заклади', NULL),
('Університети', 1),
('Коледжі', 1),
('Школи', 1),
('Бізнес організації', NULL),
('ІТ компанії', 5),
('Виробничі підприємства', 5),
('Консалтинг', 5),
('Регуляторні органи', NULL),
('Міністерства', 9),
('Державні служби', 9),
('Акредитаційні органи', 9);

-- Навчальні роки
INSERT INTO education_year (AcademicYear, StartDate, EndDate) VALUES
('2022-2023', '2022-09-01', '2023-06-30'),
('2023-2024', '2023-09-01', '2024-06-30'),
('2024-2025', '2024-09-01', '2025-06-30'),
('2025-2026', '2025-09-01', '2026-06-30');

-- Семестри
INSERT INTO education_semester (YearID, SemesterNumber, StartDate, EndDate) VALUES
(3, 1, '2024-09-01', '2024-12-25'),
(3, 2, '2025-01-15', '2025-06-30'),
(4, 1, '2025-09-01', '2025-12-25'),
(4, 2, '2026-01-15', '2026-06-30');

-- ============================================================
-- ВСТАВКА ДАНИХ: ОРГАНІЗАЦІЇ
-- ============================================================

-- Освітні організації (Університети України)
INSERT INTO organization (OrganizationName, ShortName, node_type, CategoryID, EDRPOU, blockchain_node_address, shard_id, region, is_active) VALUES
('Київський національний університет імені Тараса Шевченка', 'КНУ', 'EDUCATION', 2, '02070944', '0xedu001kyiv000000000000000000000000000001', 5, 'Kyiv', TRUE),
('Національний технічний університет України "КПІ імені Ігоря Сікорського"', 'КПІ', 'EDUCATION', 2, '02070946', '0xedu002kyiv000000000000000000000000000002', 8, 'Kyiv', TRUE),
('Харківський національний університет імені В.Н. Каразіна', 'ХНУ', 'EDUCATION', 2, '02071010', '0xedu003kharkiv000000000000000000000000003', 25, 'Kharkiv', TRUE),
('Львівський національний університет імені Івана Франка', 'ЛНУ', 'EDUCATION', 2, '02071180', '0xedu004lviv00000000000000000000000000004', 45, 'Lviv', TRUE),
('Національний університет "Львівська політехніка"', 'НУЛП', 'EDUCATION', 2, '02071210', '0xedu005lviv00000000000000000000000000005', 48, 'Lviv', TRUE),
('Дніпровський національний університет імені Олеся Гончара', 'ДНУ', 'EDUCATION', 2, '02070701', '0xedu006dnipro0000000000000000000000000006', 60, 'Dnipro', TRUE),
('Одеський національний університет імені І.І. Мечникова', 'ОНУ', 'EDUCATION', 2, '02070890', '0xedu007odesa00000000000000000000000000007', 75, 'Odesa', TRUE);

-- Бізнес організації (ІТ компанії України)
INSERT INTO organization (OrganizationName, ShortName, node_type, CategoryID, EDRPOU, blockchain_node_address, shard_id, region, is_active) VALUES
('ТОВ "SoftServe"', 'SoftServe', 'BUSINESS', 6, '30241722', '0xbiz001lviv00000000000000000000000000008', 50, 'Lviv', TRUE),
('ТОВ "EPAM Systems"', 'EPAM', 'BUSINESS', 6, '31485506', '0xbiz002kyiv000000000000000000000000000009', 10, 'Kyiv', TRUE),
('ТОВ "GlobalLogic Ukraine"', 'GlobalLogic', 'BUSINESS', 6, '34315475', '0xbiz003kyiv00000000000000000000000000010', 12, 'Kyiv', TRUE),
('ТОВ "Luxoft Ukraine"', 'Luxoft', 'BUSINESS', 6, '35619903', '0xbiz004kyiv00000000000000000000000000011', 15, 'Kyiv', TRUE),
('ТОВ "Ciklum"', 'Ciklum', 'BUSINESS', 6, '32490007', '0xbiz005kyiv00000000000000000000000000012', 18, 'Kyiv', TRUE),
('ТОВ "Ніжинський завод "Еліта"', 'Еліта', 'BUSINESS', 7, '00411930', '0xbiz006dnipro0000000000000000000000000013', 65, 'Dnipro', TRUE);

-- Регуляторні організації
INSERT INTO organization (OrganizationName, ShortName, node_type, CategoryID, EDRPOU, blockchain_node_address, shard_id, region, is_active) VALUES
('Міністерство освіти і науки України', 'МОН', 'REGULATOR', 10, '00019270', '0xreg001kyiv00000000000000000000000000014', 20, 'Kyiv', TRUE),
('Національне агентство із забезпечення якості вищої освіти', 'НАЗЯВО', 'REGULATOR', 12, '39792599', '0xreg002kyiv00000000000000000000000000015', 22, 'Kyiv', TRUE),
('Державна служба якості освіти', 'ДСЯО', 'REGULATOR', 11, '41994693', '0xreg003kyiv00000000000000000000000000016', 24, 'Kyiv', TRUE);

-- ============================================================
-- ВСТАВКА ДАНИХ: ПРИВАТНІ КОРИСТУВАЧІ
-- ============================================================

INSERT INTO person (FirstName, LastName, MiddleName, DateOfBirth, Gender, organization_id, blockchain_address, public_key) VALUES
('Олександр', 'Шевченко', 'Іванович', '2001-05-15', 'Male', 2, '0x1234567890abcdef1234567890abcdef12345678', 'pubkey_alex_001'),
('Марія', 'Коваленко', 'Петрівна', '2000-08-22', 'Female', 2, '0xabcdef1234567890abcdef1234567890abcdef12', 'pubkey_maria_002'),
('Іван', 'Мельник', 'Сергійович', '2002-03-10', 'Male', 2, '0x234567890abcdef1234567890abcdef123456789', 'pubkey_ivan_003'),
('Катерина', 'Бондаренко', 'Олександрівна', '2001-11-30', 'Female', 2, '0xbcdef1234567890abcdef1234567890abcdef123', 'pubkey_kate_004'),
('Дмитро', 'Ткаченко', 'Васильович', '2000-07-18', 'Male', 2, '0xcdef1234567890abcdef1234567890abcdef1234', 'pubkey_dmytro_005');

-- Контактна інформація
INSERT INTO person_contact (PersonID, Email, Phone, Address, EmergencyContact, EmergencyPhone) VALUES
(1, 'alex.shevchenko@gmail.com', '+380671234567', 'вул. Хрещатик, 1, Київ', 'Шевченко Іван', '+380501234567'),
(2, 'maria.kovalenko@ukr.net', '+380932345678', 'вул. Сумська, 25, Харків', 'Коваленко Петро', '+380632345678'),
(3, 'ivan.melnyk@gmail.com', '+380993456789', 'вул. Дерибасівська, 10, Одеса', 'Мельник Сергій', '+380503456789'),
(4, 'kate.bondarenko@outlook.com', '+380504567890', 'пр. Гагаріна, 15, Дніпро', 'Бондаренко Олександр', '+380674567890'),
(5, 'dmytro.tkachenko@gmail.com', '+380635678901', 'вул. Соборна, 8, Львів', 'Ткаченко Василь', '+380935678901');

-- Навички користувачів
INSERT INTO person_skill (PersonID, SkillID, ProficiencyLevelID, AcquiredDate, LastUsedDate, YearsOfExperience) VALUES
(1, 1, 4, '2020-09-01', '2025-01-20', 4),
(1, 15, 3, '2021-03-15', '2025-01-18', 3),
(1, 9, 4, '2020-11-10', '2025-01-15', 4),
(2, 3, 4, '2019-09-01', '2025-01-22', 5),
(2, 10, 4, '2020-02-20', '2025-01-20', 4),
(2, 12, 3, '2021-01-15', '2025-01-10', 3),
(3, 6, 4, '2021-06-01', '2025-01-25', 3),
(3, 21, 4, '2021-07-15', '2025-01-24', 3),
(3, 22, 3, '2021-09-10', '2025-01-20', 3),
(3, 24, 3, '2022-01-20', '2025-01-22', 2),
(4, 35, 4, '2020-09-01', '2025-01-23', 4),
(4, 36, 5, '2020-10-15', '2025-01-25', 4),
(4, 37, 3, '2021-02-10', '2025-01-15', 3),
(5, 2, 5, '2019-09-01', '2025-01-26', 5),
(5, 7, 5, '2020-03-15', '2025-01-26', 4),
(5, 8, 4, '2020-06-20', '2025-01-25', 4);

-- Мовні навички
INSERT INTO person_language (PersonID, LanguageID, ProficiencyLevel, CertificationDate) VALUES
(1, 1, 'C2', NULL),
(1, 2, 'B2', '2023-06-15'),
(2, 1, 'C2', NULL),
(2, 2, 'C1', '2022-11-20'),
(3, 1, 'C2', NULL),
(3, 2, 'B2', '2023-03-10'),
(4, 1, 'C2', NULL),
(4, 2, 'B1', '2024-01-15'),
(5, 1, 'C2', NULL),
(5, 2, 'C1', '2022-08-25');

-- ============================================================
-- ВСТАВКА ДАНИХ: ОСВІТНІ ОРГАНІЗАЦІЇ
-- ============================================================

-- Деталі освітніх організацій
INSERT INTO educational_organization (OrganizationID, EducationType, AccreditationLevel, LicenseNumber, LicenseIssueDate, RectorName, Website) VALUES
(1, 'University', 4, 'АЕ №638527', '2020-01-15', 'Бугров Володимир Анатолійович', 'https://knu.ua'),
(2, 'University', 4, 'АВ №525812', '2019-03-20', 'Якименко Юрій Іванович', 'https://kpi.ua'),
(3, 'University', 4, 'АЕ №638615', '2020-02-10', 'Муравйов Віктор Вікторович', 'https://karazin.ua'),
(4, 'University', 4, 'АВ №525920', '2019-04-15', 'Мельник Володимир Петрович', 'https://lnu.edu.ua'),
(5, 'University', 4, 'АЕ №638710', '2020-03-05', 'Кравець Тарас Григорович', 'https://lpnu.ua'),
(6, 'University', 4, 'АВ №525645', '2019-02-25', 'Поляков Микола Вікторович', 'https://dnu.dp.ua'),
(7, 'University', 4, 'АЕ №638890', '2020-04-12', 'Коваль Ігор Миколайович', 'https://onu.edu.ua');

-- Факультети (КПІ)
INSERT INTO faculty (FacultyName, EducationalOrganizationID, DeanName, EstablishedYear) VALUES
('Факультет інформатики та обчислювальної техніки', 2, 'Петренко Олександр Миколайович', 1960),
('Факультет електроніки', 2, 'Сидоренко Ігор Петрович', 1958),
('Факультет прикладної математики', 2, 'Коваленко Марія Іванівна', 1962),
('Інститут фізики та технологій', 2, 'Іванов Андрій Сергійович', 1965);

-- Кафедри (ФІОТ КПІ)
INSERT INTO educational_department (DepartmentName, FacultyID, HeadName) VALUES
('Кафедра обчислювальної техніки', 1, 'Бондар Сергій Васильович'),
('Кафедра системного програмування', 1, 'Мельник Олена Петрівна'),
('Кафедра штучного інтелекту', 1, 'Ткаченко Дмитро Олександрович'),
('Кафедра програмної інженерії', 1, 'Шевченко Ірина Миколаївна');

-- Освітні спеціальності
INSERT INTO education_specialty (SpecialtyCode, SpecialtyName, DepartmentID) VALUES
('121', 'Інженерія програмного забезпечення', 4),
('122', 'Комп\'ютерні науки', 1),
('123', 'Комп\'ютерна інженерія', 1),
('124', 'Системний аналіз', 3),
('126', 'Інформаційні системи та технології', 2),
('113', 'Прикладна математика', NULL),
('151', 'Автоматизація та комп\'ютерно-інтегровані технології', NULL);

-- Студентські групи
INSERT INTO student_group (GroupName, SpecialtyID, CourseNumber, FormID, YearID) VALUES
('ІП-21', 1, 4, 1, 3),
('КН-31', 2, 3, 1, 3),
('КІ-41', 3, 4, 1, 3),
('СА-22', 4, 3, 1, 3),
('ІП-11м', 1, 1, 1, 4);

-- Студенти
INSERT INTO student (PersonID, StudentNumber, GroupID, EnrollmentDate, ExpectedGraduationDate, CurrentStatus, blockchain_student_id) VALUES
(1, 'KPI-2021-001234', 1, '2021-09-01', '2025-06-30', 'Active', '0xstudent_alex_hash_001'),
(2, 'KPI-2020-005678', 2, '2020-09-01', '2025-06-30', 'Active', '0xstudent_maria_hash_002'),
(3, 'KPI-2021-009012', 3, '2021-09-01', '2025-06-30', 'Active', '0xstudent_ivan_hash_003'),
(4, 'KPI-2021-003456', 4, '2021-09-01', '2025-06-30', 'Active', '0xstudent_kate_hash_004'),
(5, 'KPI-2020-007890', 1, '2020-09-01', '2024-06-30', 'Graduated', '0xstudent_dmytro_hash_005');

-- Навчальні дисципліни
INSERT INTO education_discipline (DisciplineName, DisciplineCode, DepartmentID, CreditsECTS) VALUES
('Алгоритми та структури даних', 'CS-201', 1, 6.0),
('Бази даних', 'CS-301', 2, 5.0),
('Штучний інтелект', 'AI-401', 3, 6.0),
('Розробка веб-додатків', 'SE-302', 4, 5.0),
('Блокчейн технології', 'BC-501', 2, 4.0),
('Машинне навчання', 'ML-402', 3, 6.0),
('Архітектура програмного забезпечення', 'SE-403', 4, 5.0);

-- Викладачі
INSERT INTO education_teacher (PersonID, DepartmentID, PositionTitle, AcademicDegree, AcademicTitle, HireDate) VALUES
(1, 3, 'Асистент', 'None', 'None', '2024-09-01'),
(2, 4, 'Викладач', 'None', 'None', '2023-09-01');

-- Навчальне навантаження
INSERT INTO education_teaching_load (TeacherID, DisciplineID, GroupID, SemesterID, LectureHours, PracticeHours, LabHours) VALUES
(1, 3, 2, 1, 32, 16, 32),
(2, 4, 1, 1, 32, 0, 48);

-- Документи про освіту
INSERT INTO education_document (StudentID, DocumentType, DocumentSeries, DocumentNumber, IssueDate, SpecialtyID, QualificationLevel, HonorsDegree, blockchain_document_hash, ipfs_cid) VALUES
(5, 'Diploma', 'КВ', '12345678', '2024-07-01', 1, 'Bachelor', 'With Honors', '0xdiploma_dmytro_hash_2024', 'QmDiplomaDmytro12345');

-- Контракти на навчання
INSERT INTO education_contract (StudentID, ContractNumber, SignDate, StartDate, EndDate, TuitionFee, ContractType) VALUES
(1, 'KPI-2021-001234-CT', '2021-08-15', '2021-09-01', '2025-06-30', 0.00, 'Budget'),
(2, 'KPI-2020-005678-CT', '2020-08-20', '2020-09-01', '2025-06-30', 0.00, 'Budget'),
(3, 'KPI-2021-009012-CT', '2021-08-18', '2021-09-01', '2025-06-30', 45000.00, 'Contract'),
(4, 'KPI-2021-003456-CT', '2021-08-22', '2021-09-01', '2025-06-30', 0.00, 'Budget');

-- Платежі за навчання
INSERT INTO education_payments (ContractID, PaymentDate, Amount, PaymentPeriod, PaymentMethod) VALUES
(3, '2024-09-10', 22500.00, 'Семестр 1, 2024-2025', 'Bank Transfer'),
(3, '2025-01-20', 22500.00, 'Семестр 2, 2024-2025', 'Bank Transfer');

-- Оцінки студентів
INSERT INTO education_grades (StudentID, DisciplineID, SemesterID, Grade, ECTSGrade, ExamDate, TeacherID, grade_blockchain_hash) VALUES
(1, 3, 1, 95, 'A', '2024-12-20', 1, '0xgrade_alex_ai_95_hash'),
(2, 4, 1, 88, 'B', '2024-12-22', 2, '0xgrade_maria_web_88_hash'),
(3, 3, 1, 92, 'A', '2024-12-20', 1, '0xgrade_ivan_ai_92_hash'),
(4, 4, 1, 85, 'B', '2024-12-22', 2, '0xgrade_kate_web_85_hash');

-- ============================================================
-- ВСТАВКА ДАНИХ: БІЗНЕС ОРГАНІЗАЦІЇ
-- ============================================================

-- Відділи (SoftServe)
INSERT INTO department (DepartmentName, OrganizationID, ParentDepartmentID, HeadPersonID) VALUES
('Research & Development', 8, NULL, NULL),
('DevOps Team', 8, 1, NULL),
('QA Department', 8, NULL, NULL),
('HR Department', 8, NULL, NULL),
('Blockchain Lab', 8, 1, NULL);

-- Посади
INSERT INTO job_position (PositionName, DepartmentID, SeniorityLevel, RequiredSkills) VALUES
('Junior Software Engineer', 1, 'Junior', '[1,2,7,11]'),
('Middle Software Engineer', 1, 'Middle', '[1,2,7,9,11,12]'),
('Senior Software Engineer', 1, 'Senior', '[1,2,5,7,9,11,12,13]'),
('Team Lead', 1, 'Lead', '[1,2,5,25,31,32,34]'),
('DevOps Engineer', 2, 'Middle', '[5,11,13,14]'),
('QA Engineer', 3, 'Middle', '[1,2,33]'),
('Blockchain Developer', 5, 'Senior', '[1,6,21,22,23,24]'),
('Project Manager', 1, 'Manager', '[25,26,31,32]'),
('HR Manager', 4, 'Manager', '[31,32,34]');

-- Філії
INSERT INTO branch (BranchName, BranchAddress, OrganizationID, CityID, HeadPersonID) VALUES
('SoftServe Kyiv Office', 'вул. Богдана Хмельницького, 17-19, Київ', 8, 1, NULL),
('SoftServe Lviv HQ', 'вул. Кульпарківська, 226а, Львів', 8, 7, NULL),
('EPAM Kharkiv Office', 'пл. Конституції, 1, Харків', 9, 2, NULL);

-- Розташування організацій
INSERT INTO organization_location (OrganizationID, CityID, Address, IsHeadquarters) VALUES
(8, 7, 'вул. Кульпарківська, 226а, Львів', TRUE),
(8, 1, 'вул. Богдана Хмельницького, 17-19, Київ', FALSE),
(9, 1, 'вул. Жилянська, 48-50, Київ', TRUE),
(10, 1, 'вул. Володимирська, 63, Київ', TRUE),
(11, 1, 'вул. Лютеранська, 3, Київ', TRUE),
(12, 1, 'вул. Амосова, 12, Київ', TRUE);

-- Ставки зарплат
INSERT INTO salary_rate (PositionID, MinSalary, MaxSalary, Currency, EffectiveDate) VALUES
(1, 25000.00, 40000.00, 'UAH', '2024-01-01'),
(2, 50000.00, 80000.00, 'UAH', '2024-01-01'),
(3, 90000.00, 150000.00, 'UAH', '2024-01-01'),
(4, 120000.00, 200000.00, 'UAH', '2024-01-01'),
(5, 70000.00, 120000.00, 'UAH', '2024-01-01'),
(6, 45000.00, 75000.00, 'UAH', '2024-01-01'),
(7, 100000.00, 180000.00, 'UAH', '2024-01-01'),
(8, 80000.00, 130000.00, 'UAH', '2024-01-01');

-- Досвід роботи
INSERT INTO experience (StartDate, EndDate, ActivityType, DocumentType, AdditionalInfo, PersonID, OrganizationID, blockchain_experience_hash, tokens_earned) VALUES
('2024-06-01', '2024-08-31', 'Internship', 'Certificate', 'Літня стажування в SoftServe', 1, 8, '0xexp_alex_softserve_summer2024', 100),
('2024-09-01', NULL, 'Project', 'Reference', 'Робота над blockchain проектом', 3, 8, '0xexp_ivan_blockchain_project', 100),
('2023-07-01', '2023-09-15', 'Internship', 'Certificate', 'Стажування в EPAM', 2, 9, '0xexp_maria_epam_summer2023', 100),
('2024-03-01', '2024-05-31', 'Project', 'Reference', 'UI/UX дизайн для мобільного додатку', 4, 10, '0xexp_kate_globallogic_design', 100);

-- Комплексний зв'язок досвіду
INSERT INTO person_organization_experience_position (PersonID, OrganizationID, ExperienceID, PositionID, StartDate, EndDate, IsCurrentPosition, ResponsibilitiesJSON) VALUES
(1, 8, 1, 1, '2024-06-01', '2024-08-31', FALSE, '["Розробка backend API", "Написання unit тестів", "Code review"]'),
(3, 8, 2, 7, '2024-09-01', NULL, TRUE, '["Розробка smart contracts", "Інтеграція Web3", "Тестування DApp"]'),
(2, 9, 3, 1, '2023-07-01', '2023-09-15', FALSE, '["Frontend розробка на React", "Робота з REST API"]'),
(4, 10, 4, 1, '2024-03-01', '2024-05-31', FALSE, '["Створення UI макетів", "Прототипування", "Usability тестування"]');

-- Підтвердження навичок
INSERT INTO skill_endorsement (PersonSkillID, EndorserOrganizationID, EndorserPersonID, EndorsementDate, Comments, blockchain_endorsement_hash, VerificationStatus) VALUES
(1, 8, NULL, '2024-08-31', 'Продемонстрував відмінні навички Python розробки', '0xendorse_alex_python_softserve', 'Verified'),
(7, 8, NULL, '2024-09-30', 'Якісна розробка smart contracts', '0xendorse_ivan_solidity_softserve', 'Verified'),
(4, 9, NULL, '2023-09-15', 'Ефективна робота з Java та Spring', '0xendorse_maria_java_epam', 'Verified'),
(10, 10, NULL, '2024-05-31', 'Креативні UI/UX рішення', '0xendorse_kate_design_globallogic', 'Verified');

-- Вакансії
INSERT INTO job_vacancy (OrganizationID, PositionID, VacancyTitle, Description, RequiredSkillsJSON, SalaryMin, SalaryMax, PostedDate, ClosingDate, Status) VALUES
(8, 7, 'Blockchain Developer', 'Розробка DeFi платформи на Ethereum', '[6,21,22,23,24,1]', 100000.00, 180000.00, '2025-01-15', '2025-02-28', 'Open'),
(9, 3, 'Senior Software Engineer (Java)', 'Розробка enterprise систем', '[3,10,12,25,26]', 90000.00, 150000.00, '2025-01-10', '2025-02-15', 'Open'),
(10, 2, 'Middle Frontend Developer', 'Розробка React додатків', '[2,7,8,35,36]', 50000.00, 80000.00, '2025-01-20', '2025-03-01', 'Open');

-- ============================================================
-- ВСТАВКА ДАНИХ: РЕГУЛЯТОРНІ ОРГАНИ
-- ============================================================

-- Регуляторні документи
INSERT INTO regulatory_document (RegulatorOrganizationID, DocumentType, DocumentNumber, DocumentTitle, IssueDate, EffectiveDate, ExpiryDate, blockchain_document_hash, ipfs_cid) VALUES
(14, 'Law', '1556-VII', 'Закон України "Про вищу освіту"', '2014-07-01', '2014-09-06', NULL, '0xlaw_higher_education_2014', 'QmLawHigherEdu2014'),
(15, 'Standard', 'НАЗЯВО-01-2023', 'Стандарт вищої освіти за спеціальністю 121', '2023-03-15', '2023-09-01', NULL, '0xstandard_121_2023', 'QmStandard121_2023'),
(14, 'Regulation', 'МОН-1234', 'Положення про дистанційне навчання', '2024-01-20', '2024-02-01', NULL, '0xreg_distance_learning_2024', 'QmRegDistanceLearning');

-- Ліцензії освітніх закладів
INSERT INTO education_license (EducationalOrganizationID, LicenseNumber, IssueDate, ExpiryDate, IssuedByOrganizationID, LicenseScope, Status, blockchain_license_hash) VALUES
(2, 'АВ №525812', '2019-03-20', NULL, 14, 'Спеціальності 121-126, рівні: бакалавр, магістр, PhD', 'Active', '0xlicense_kpi_2019'),
(1, 'АЕ №638527', '2020-01-15', NULL, 14, 'Всі природничі та гуманітарні спеціальності', 'Active', '0xlicense_knu_2020'),
(4, 'АВ №525920', '2019-04-15', NULL, 14, 'Спеціальності гуманітарного профілю', 'Active', '0xlicense_lnu_2019');

-- Акредитації
INSERT INTO accreditation (EducationalOrganizationID, SpecialtyID, AccreditationLevel, CertificateNumber, IssueDate, ExpiryDate, IssuedByOrganizationID, Status, blockchain_accreditation_hash) VALUES
(2, 1, 4, 'НАЗЯВО-АК-121-2023-001', '2023-06-15', '2028-06-14', 15, 'Active', '0xaccred_kpi_121_2023'),
(2, 2, 4, 'НАЗЯВО-АК-122-2023-002', '2023-07-20', '2028-07-19', 15, 'Active', '0xaccred_kpi_122_2023'),
(2, 3, 4, 'НАЗЯВО-АК-123-2023-003', '2023-08-10', '2028-08-09', 15, 'Active', '0xaccred_kpi_123_2023');

-- Аудити
INSERT INTO audit_inspection (InspectedOrganizationID, InspectorOrganizationID, InspectionType, InspectionDate, InspectionScope, Findings, ComplianceStatus, ActNumber, blockchain_audit_hash) VALUES
(2, 16, 'Planned', '2024-10-15', 'Перевірка якості освітніх програм за спеціальністю 121', 'Виявлено незначні недоліки в оформленні робочих програм', 'Minor Issues', 'ДСЯО-АКТ-2024-1234', '0xaudit_kpi_2024_10'),
(1, 15, 'Planned', '2024-11-20', 'Акредитація освітніх програм', 'Всі вимоги виконані', 'Compliant', 'НАЗЯВО-АКТ-2024-5678', '0xaudit_knu_2024_11'),
(8, 16, 'Unscheduled', '2024-12-05', 'Перевірка умов праці', 'Виявлено порушення техніки безпеки', 'Major Issues', 'ДСЯО-АКТ-2024-9012', '0xaudit_softserve_2024_12');

-- Скарги
INSERT INTO complaint (ComplainantPersonID, TargetOrganizationID, ReceivedByOrganizationID, ComplaintDate, ComplaintType, Description, Status, ResolutionDate, ResolutionDetails) VALUES
(1, 2, 14, '2024-12-01', 'Quality', 'Неякісне викладання дисципліни "Алгоритми"', 'Under Review', NULL, NULL),
(4, 10, 16, '2024-11-15', 'Discrimination', 'Дискримінація при прийомі на стажування', 'Resolved', '2024-12-20', 'Проведено розслідування, організація попереджена');

-- ============================================================
-- ВСТАВКА ДАНИХ: ПРОДУКТИ ТА ТОКЕНІЗАЦІЯ
-- ============================================================

-- Продукти/Проекти
INSERT INTO product (ProductName, OrganizationID, Description, ProductType, LaunchDate, Status, TechnologyStack, TeamSize, Budget) VALUES
('Blockchain Diploma Platform', 2, 'Платформа для верифікації дипломів на blockchain', 'Software', '2024-09-01', 'Development', '{"backend":"Go","blockchain":"Ethereum","frontend":"React"}', 5, 500000.00),
('DeFi Learning Platform', 8, 'Освітня платформа з токенізацією знань', 'Educational', '2024-06-01', 'Active', '{"blockchain":"Ethereum","smart-contracts":"Solidity","frontend":"React"}', 8, 1200000.00),
('AI-Powered CV Generator', 9, 'Автоматична генерація CV на основі blockchain даних', 'Software', '2024-10-15', 'Development', '{"ai":"Python+TensorFlow","backend":"Java","frontend":"Angular"}', 6, 800000.00);

-- Участь у проектах
INSERT INTO product_participant (ProductID, PersonID, Role, StartDate, EndDate, ContributionDescription, tokens_earned) VALUES
(1, 1, 'Backend Developer', '2024-09-01', NULL, 'Розробка Go мікросервісів для блокчейн інтеграції', 100),
(1, 3, 'Blockchain Developer', '2024-09-01', NULL, 'Розробка smart contracts для зберігання дипломів', 100),
(2, 3, 'Lead Blockchain Developer', '2024-06-01', NULL, 'Архітектура токенізації та розробка DeFi модулів', 150),
(3, 2, 'Java Developer', '2024-10-15', NULL, 'Backend API для AI обробки даних', 100),
(3, 4, 'UI/UX Designer', '2024-10-15', NULL, 'Дизайн інтерфейсу CV генератора', 100);

-- Токени користувачів
INSERT INTO blockchain_token (PersonID, TokenBalance, TokensEarned, TokensSpent, wallet_address) VALUES
(1, 200, 200, 0, '0x1234567890abcdef1234567890abcdef12345678'),
(2, 200, 200, 0, '0xabcdef1234567890abcdef1234567890abcdef12'),
(3, 350, 350, 0, '0x234567890abcdef1234567890abcdef123456789'),
(4, 200, 200, 0, '0xbcdef1234567890abcdef1234567890abcdef123'),
(5, 100, 100, 0, '0xcdef1234567890abcdef1234567890abcdef1234');

-- Транзакції токенів
INSERT INTO token_transaction (FromPersonID, ToPersonID, Amount, TransactionType, RelatedEntityType, RelatedEntityID, TransactionDate, blockchain_tx_hash, Description) VALUES
(NULL, 1, 100, 'Reward', 'Experience', 1, '2024-08-31 18:00:00', '0xtx_alex_internship_reward_001', 'Нагорода за літнє стажування в SoftServe'),
(NULL, 3, 100, 'Reward', 'Experience', 2, '2024-09-30 15:00:00', '0xtx_ivan_blockchain_reward_002', 'Нагорода за blockchain проект'),
(NULL, 2, 100, 'Reward', 'Experience', 3, '2023-09-15 17:00:00', '0xtx_maria_epam_reward_003', 'Нагорода за стажування в EPAM'),
(NULL, 4, 100, 'Reward', 'Experience', 4, '2024-05-31 16:00:00', '0xtx_kate_design_reward_004', 'Нагорода за UI/UX дизайн'),
(NULL, 1, 100, 'Reward', 'Product', 1, '2024-11-30 12:00:00', '0xtx_alex_product1_reward_005', 'Нагорода за участь у Blockchain Diploma Platform'),
(NULL, 3, 100, 'Reward', 'Product', 1, '2024-11-30 12:05:00', '0xtx_ivan_product1_reward_006', 'Нагорода за blockchain розробку'),
(NULL, 3, 150, 'Reward', 'Product', 2, '2024-12-15 14:00:00', '0xtx_ivan_product2_reward_007', 'Нагорода за лідерство в DeFi платформі'),
(NULL, 2, 100, 'Reward', 'Product', 3, '2024-12-20 11:00:00', '0xtx_maria_product3_reward_008', 'Нагорода за backend розробку AI CV'),
(NULL, 4, 100, 'Reward', 'Product', 3, '2024-12-20 11:05:00', '0xtx_kate_product3_reward_009', 'Нагорода за дизайн AI CV');

-- NFT сертифікати
INSERT INTO nft_certificate (PersonID, CertificateType, RelatedDocumentID, TokenID, ContractAddress, ipfs_metadata_cid, ipfs_image_cid, MintDate, blockchain_mint_hash) VALUES
(5, 'Diploma', 1, 'NFT-DIPLOMA-KPI-001', '0xNFTContract000000000000000000000000000001', 'QmMetadataDiplomaDmytro001', 'QmImageDiplomaDmytro001', '2024-07-15 10:00:00', '0xmint_diploma_dmytro_001'),
(1, 'Skill', 1, 'NFT-SKILL-PYTHON-001', '0xNFTContract000000000000000000000000000001', 'QmMetadataSkillAlexPython', 'QmImageSkillAlexPython', '2024-09-01 15:00:00', '0xmint_skill_alex_python_001'),
(3, 'Skill', 7, 'NFT-SKILL-SOLIDITY-001', '0xNFTContract000000000000000000000000000001', 'QmMetadataSkillIvanSolidity', 'QmImageSkillIvanSolidity', '2024-10-01 12:00:00', '0xmint_skill_ivan_solidity_001');

-- ============================================================
-- ЗАВЕРШЕННЯ СКРИПТУ
-- ============================================================

SELECT 'База даних skillsdb_20 успішно створена!' as Status;
SELECT COUNT(*) as 'Кількість таблиць' FROM information_schema.tables WHERE table_schema = 'skillsdb_20';
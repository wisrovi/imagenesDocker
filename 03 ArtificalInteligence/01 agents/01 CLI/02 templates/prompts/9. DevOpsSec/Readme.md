# Mejoras adicionales recomendadas para la arquitectura

Existen varias decisiones técnicas que conviene incorporar para fortalecer la protección de microservicios de inteligencia artificial, especialmente cuando se distribuyen mediante contenedores Docker y se despliegan en clústeres Kubernetes.

## 1. Decisiones técnicas recomendadas

| Elemento | Recomendación | Motivo |
|---|---|---|
| **Nuitka** | Compilar los módulos propietarios individualmente. | Evita problemas de compatibilidad con librerías complejas de inteligencia artificial y facilita el mantenimiento. |
| **Modelos de IA** | AES-256-GCM + carga desde memoria. | Protege los modelos almacenados y distribuidos, evitando mantener pesos descifrados en disco. |
| **Gestión de claves** | Vault + External Secrets Operator (ESO). | Evita distribuir claves y credenciales dentro de las imágenes Docker o repositorios. |
| **Contenedores** | Utilizar Distroless cuando sea compatible. | Reduce la superficie de ataque eliminando herramientas y componentes innecesarios. |
| **Imágenes Docker** | Cosign + SBOM + escaneo de vulnerabilidades. | Mejora la trazabilidad, integridad y seguridad de la cadena de suministro de software. |

## 2. Mejoras adicionales para una segunda versión

### 2.1. Protección mediante NVIDIA GPU

Cuando el microservicio utiliza GPU, existe una consideración importante: los modelos descifrados deben estar disponibles para el proceso de inferencia, ya sea en memoria RAM o en memoria de la GPU.

Por tanto, el cifrado en disco no protege completamente los pesos frente a un atacante con privilegios suficientes sobre el host, capacidad para inspeccionar la memoria del proceso o acceso al entorno de ejecución.

**Recomendación:**

Evaluar tecnologías como [NVIDIA Confidential Computing](https://www.nvidia.com/en-us/data-center/solutions/confidential-computing/), siempre que el hardware, los controladores y la infraestructura sean compatibles.

El objetivo es añadir mecanismos de protección durante la ejecución, complementando el cifrado en reposo.

### 2.2. Protección contra manipulación

Incorporar un sistema de verificación de integridad que permita detectar modificaciones no autorizadas en los componentes distribuidos.

Elementos que deben verificarse:

- Hash SHA-256 de los módulos compilados.
- Hash de los modelos cifrados.
- Firma criptográfica de los manifiestos.
- Firma de las imágenes Docker.
- Procedencia y trazabilidad del proceso de compilación (Build Provenance).

**Objetivo:**

Garantizar que los componentes desplegados corresponden a los artefactos generados durante el proceso de construcción autorizado y detectar posibles manipulaciones.

### 2.3. Separación entre construcción y ejecución

Mantener dos entornos completamente diferenciados:

| Entorno | Responsabilidades | Componentes |
|---|---|---|
| **Build Environment** | Compilación, preparación y generación de artefactos. | Python, Nuitka, GCC, herramientas de compilación, herramientas de cifrado y Cosign. |
| **Runtime Environment** | Ejecución del microservicio protegido. | Runtime Python, módulos compilados, dependencias necesarias y modelos cifrados. |

**Objetivo:**

Evitar que las herramientas utilizadas durante la construcción terminen distribuyéndose dentro del contenedor de producción.

Esta separación también permite reducir el tamaño de las imágenes, minimizar dependencias y limitar la superficie de ataque.

## 3. Recomendación arquitectónica final

Este proyecto debe concebirse como una **plataforma de protección de propiedad intelectual para microservicios de inteligencia artificial**, no simplemente como un generador de Dockerfiles.

Su responsabilidad principal debe ser:

1. Preservar la equivalencia funcional entre el microservicio original y su versión protegida.
2. Proteger los algoritmos y la lógica de negocio mediante compilación nativa.
3. Proteger los modelos de inteligencia artificial mediante cifrado y mecanismos seguros de carga.
4. Centralizar la gestión de secretos y credenciales.
5. Reducir la superficie de ataque de los contenedores.
6. Garantizar la integridad y autenticidad de los artefactos distribuidos.
7. Proporcionar evidencias verificables de las medidas de seguridad implementadas.

**Resultado esperado:** disponer de microservicios de IA protegidos, reproducibles, verificables y preparados para su distribución en entornos corporativos mediante Docker, Harbor y Kubernetes.
